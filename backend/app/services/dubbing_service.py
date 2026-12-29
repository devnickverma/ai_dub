"""Phase 5 Video Dubbing service: multilingual Nova-3 STT, F0 pitch gender matching, dB/distance matching & FFmpeg mux."""

import asyncio
import json
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
from fastapi import HTTPException

from app.services import gemini_service, video_service

DEEPGRAM_LISTEN_URL = "https://api.deepgram.com/v1/listen"

CLOUD_SPEAKER_VOICES: list[str] = [
    "aura-2-thalia-en",
    "aura-2-apollo-en",
    "aura-2-andromeda-en",
    "aura-2-orion-en",
    "aura-2-asteria-en",
]

# Pitch-tier voice buckets (Hz)
DEEP_MALE_VOICES = ["aura-2-zeus-en", "aura-2-odysseus-en"]                     # median_f0 < 120 Hz
MID_MALE_VOICES = ["aura-2-apollo-en", "aura-2-orion-en", "aura-2-arcas-en", "aura-2-aries-en"]  # 120 <= f0 < 165 Hz
WARM_FEMALE_VOICES = ["aura-2-thalia-en", "aura-2-helena-en", "aura-2-hera-en"]   # 165 <= f0 < 215 Hz
BRIGHT_FEMALE_VOICES = ["aura-2-andromeda-en", "aura-2-athena-en", "aura-2-asteria-en"]  # f0 >= 215 Hz

LANG_NAMES: dict[str, str] = {
    "EN": "English",
    "ZH": "Chinese (Mandarin)",
    "JA": "Japanese",
    "ES": "Spanish",
    "AR": "Arabic",
}


def _get_ffmpeg_bin() -> str:
    bin_path = shutil.which("ffmpeg")
    if not bin_path:
        raise HTTPException(status_code=500, detail="FFmpeg is not installed on PATH.")
    return bin_path


def _find_ffprobe_bin() -> Optional[str]:
    return shutil.which("ffprobe")


def _run_subprocess(cmd: list[str], error_prefix: str) -> subprocess.CompletedProcess[bytes]:
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()[-500:]
        raise HTTPException(status_code=500, detail=f"{error_prefix}: {err}")
    return res


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Probe duration, resolution, fps, and audio presence via ffprobe (with ffmpeg fallback)."""
    ffprobe_bin = _find_ffprobe_bin()
    if ffprobe_bin:
        res = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,width,height,r_frame_rate",
                "-of",
                "json",
                str(video_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            try:
                data = json.loads(res.stdout)
                fmt_dur = float(data.get("format", {}).get("duration") or 0.0)
                streams = data.get("streams", [])
                v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
                has_audio = any(s.get("codec_type") == "audio" for s in streams)
                fps = 24.0
                raw_fps = str(v_stream.get("r_frame_rate") or "24/1")
                if "/" in raw_fps:
                    num, den = raw_fps.split("/", 1)
                    if float(den) > 0:
                        fps = round(float(num) / float(den), 2)
                return {
                    "duration_sec": round(fmt_dur, 2),
                    "width": int(v_stream.get("width") or 0) or None,
                    "height": int(v_stream.get("height") or 0) or None,
                    "fps": fps,
                    "has_audio": has_audio,
                }
            except Exception:
                pass

    dur = video_service.probe_media_duration(video_path) or 0.0
    return {"duration_sec": round(dur, 2), "width": None, "height": None, "fps": None, "has_audio": True}


def generate_poster_jpeg(video_path: Path, poster_path: Path) -> None:
    """Extract a poster JPEG frame for UI thumbnail preview."""
    ffmpeg_bin = _get_ffmpeg_bin()
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            "0.2",
            "-i",
            str(video_path),
            "-vframes",
            "1",
            "-vf",
            "scale='min(640,iw)':-2",
            "-q:v",
            "4",
            str(poster_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0 or not poster_path.is_file():
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(video_path), "-vframes", "1", "-q:v", "4", str(poster_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def extract_source_audio_16k(video_path: Path, wav_out: Path) -> None:
    """Extract untouched 16 kHz mono PCM WAV for exact dB measurement, F0 estimation, and speaker ref clips."""
    ffmpeg_bin = _get_ffmpeg_bin()
    _run_subprocess(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_out),
        ],
        "FFmpeg source audio extraction failed",
    )


def extract_stt_audio_16k(video_path: Path, stt_wav_out: Path) -> None:
    """Extract dynamics-normalized 16 kHz mono WAV strictly for Deepgram STT so quiet speakers are captured."""
    ffmpeg_bin = _get_ffmpeg_bin()
    _run_subprocess(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-af",
            "highpass=f=80,dynaudnorm=f=150:g=15:p=0.9",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(stt_wav_out),
        ],
        "FFmpeg STT audio extraction failed",
    )


def _extract_word_languages(words: list[dict[str, Any]], fallback_lang: str) -> list[str]:
    langs: list[str] = []
    for w in words:
        wl = str(w.get("language") or "").strip().lower()
        if wl and wl not in langs:
            langs.append(wl)
    if not langs and fallback_lang:
        langs.append(fallback_lang.lower())
    return langs or ["en"]


def _has_word_chars(text: str) -> bool:
    """Return True if text contains at least one letter/digit/CJK/Kana/Devanagari/Arabic char."""
    return bool(re.search(r"[^\W_]", text or "", re.UNICODE))


def _strip_punct_len(text: str) -> int:
    return len(re.sub(r"[\W_]+", "", text or "", flags=re.UNICODE))


def _is_cjk_text(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text or ""))


def _join_segment_texts(a: str, b: str) -> str:
    a_s, b_s = a.strip(), b.strip()
    if not a_s:
        return b_s
    if not b_s:
        return a_s
    if _is_cjk_text(a_s[-1]) and _is_cjk_text(b_s[0]):
        return f"{a_s}{b_s}"
    return f"{a_s} {b_s}"


def _split_words_by_speaker(
    words: list[dict[str, Any]],
    fallback_spk: int,
    fallback_lang: str,
) -> list[dict[str, Any]]:
    """Group word list into speaker runs, smoothing transient flickers and mid-word splits."""
    if not words:
        return []
    runs: list[list[dict[str, Any]]] = []
    for w in words:
        spk = int(w["speaker"]) if w.get("speaker") is not None else fallback_spk
        if not runs or runs[-1][0]["_spk"] != spk:
            runs.append([{"_spk": spk, **w}])
        else:
            runs[-1].append({"_spk": spk, **w})

    # Smooth ONLY true mid-word / sub-0.15s-gap transient flickers; preserve real short speaker turns (e.g. "Okay", "Right", female interjections)
    if len(runs) > 1:
        smoothed: list[list[dict[str, Any]]] = []
        for idx, run in enumerate(runs):
            run_txt = "".join(str(w.get("punctuated_word") or w.get("word") or "").strip() for w in run)
            r_start = float(run[0].get("start") or 0.0)
            r_end = float(run[-1].get("end") or r_start)
            r_dur = max(0.0, r_end - r_start)
            prev_end = float(smoothed[-1][-1].get("end") or r_start) if smoothed else r_start
            gap_from_prev = r_start - prev_end
            is_transient = bool(smoothed) and gap_from_prev < 0.15 and len(run) < 3 and r_dur < 0.45
            is_midword_tail = bool(smoothed) and gap_from_prev < 0.12 and _strip_punct_len(run_txt) <= 2

            if (is_transient or is_midword_tail) and smoothed:
                target_spk = smoothed[-1][0]["_spk"]
                for w in run:
                    w["_spk"] = target_spk
                smoothed[-1].extend(run)
            elif not smoothed and len(run) < 3 and r_dur < 0.45 and idx + 1 < len(runs):
                nxt_run = runs[idx + 1]
                nxt_start = float(nxt_run[0].get("start") or r_end)
                nxt_dur = max(0.0, float(nxt_run[-1].get("end") or 0.0) - nxt_start)
                if (nxt_start - r_end) < 0.15 and (len(nxt_run) >= 3 or nxt_dur >= 0.9):
                    next_spk = nxt_run[0]["_spk"]
                    for w in run:
                        w["_spk"] = next_spk
                    runs[idx + 1] = run + nxt_run
                else:
                    smoothed.append(run)
            else:
                if smoothed and smoothed[-1][0]["_spk"] == run[0]["_spk"]:
                    smoothed[-1].extend(run)
                else:
                    smoothed.append(run)
        runs = smoothed

    out: list[dict[str, Any]] = []
    for run in runs:
        joiner = "" if any(_is_cjk_text(str(w.get("word") or "")) for w in run) else " "
        txt = joiner.join(str(w.get("punctuated_word") or w.get("word") or "").strip() for w in run).strip()
        if not txt or not _has_word_chars(txt):
            continue
        st = round(float(run[0].get("start") or 0.0), 3)
        en = round(max(st + 0.15, float(run[-1].get("end") or (st + 0.5))), 3)
        spk = int(run[0]["_spk"])
        langs = _extract_word_languages(run, fallback_lang)
        out.append(
            {
                "start": st,
                "end": en,
                "speaker": spk,
                "speaker_label": f"Speaker {spk}",
                "source_text": txt,
                "detected_language": langs[0],
                "detected_languages": langs,
            }
        )
    return out


def _postprocess_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop non-speech/punctuation-only lines, merge close same-speaker fragments, and clamp overlaps."""
    filtered = [
        s
        for s in segments
        if _has_word_chars(str(s.get("source_text") or ""))
        and (float(s.get("end", 0.0)) - float(s.get("start", 0.0))) >= 0.08
    ]
    if not filtered:
        return []

    filtered.sort(key=lambda s: (float(s["start"]), float(s["end"])))

    merged: list[dict[str, Any]] = []
    for seg in filtered:
        if merged:
            prev = merged[-1]
            gap = float(seg["start"]) - float(prev["end"])
            prev_dur = float(prev["end"]) - float(prev["start"])
            cur_dur = float(seg["end"]) - float(seg["start"])
            is_broken_fragment = (
                prev_dur < 0.35
                or cur_dur < 0.35
                or _strip_punct_len(prev["source_text"]) <= 2
                or _strip_punct_len(seg["source_text"]) <= 2
            )
            # Only join sub-0.15s broken word fragments; do NOT merge across pauses
            if prev["speaker_label"] == seg["speaker_label"] and gap <= 0.15 and is_broken_fragment:
                prev["end"] = round(max(float(prev["end"]), float(seg["end"])), 3)
                prev["source_text"] = _join_segment_texts(prev["source_text"], seg["source_text"])
                langs = list(prev.get("detected_languages") or [])
                for lg in seg.get("detected_languages") or []:
                    if lg not in langs:
                        langs.append(lg)
                prev["detected_languages"] = langs or ["en"]
                prev["detected_language"] = prev["detected_languages"][0]
                continue
        merged.append(dict(seg))

    # Clamp any remaining overlaps so two dubbed tracks never talk over each other
    for i in range(len(merged) - 1):
        cur = merged[i]
        nxt = merged[i + 1]
        if float(cur["end"]) > float(nxt["start"]) - 0.02:
            clamped_end = round(float(nxt["start"]) - 0.02, 3)
            if clamped_end >= float(cur["start"]) + 0.15:
                cur["end"] = clamped_end
            else:
                cur["end"] = round(float(cur["start"]) + 0.15, 3)
                if float(nxt["start"]) < float(cur["end"]) + 0.02:
                    nxt["start"] = round(float(cur["end"]) + 0.02, 3)
                    if float(nxt["end"]) < float(nxt["start"]) + 0.15:
                        nxt["end"] = round(float(nxt["start"]) + 0.15, 3)

    for idx, seg in enumerate(merged):
        seg["index"] = idx
    return merged


def parse_deepgram_utterances(dg_json: dict[str, Any], default_lang: str = "en") -> list[dict[str, Any]]:
    """Normalize Deepgram Nova-3 multilingual diarized utterances, splitting mid-utterance speaker switches."""
    results = dg_json.get("results") or {}
    channels = results.get("channels") or []
    ch_alt = (channels[0].get("alternatives") or [{}])[0] if channels else {}
    ch_words: list[dict[str, Any]] = ch_alt.get("words") or []
    ch_lang = str((channels[0].get("detected_language") if channels else None) or default_lang).lower()

    utterances = results.get("utterances") or []
    segments: list[dict[str, Any]] = []

    for utt in utterances:
        txt = (utt.get("transcript") or "").strip()
        if not txt:
            continue
        start = round(float(utt.get("start") or 0.0), 3)
        end = round(max(start + 0.25, float(utt.get("end") or (start + 1.0))), 3)
        fb_lang = str(utt.get("language") or ch_lang or "en").lower()
        utt_words = utt.get("words") or [
            w for w in ch_words if float(w.get("start", 0.0)) >= start - 0.05 and float(w.get("end", 0.0)) <= end + 0.05
        ]

        word_spks = [int(w["speaker"]) for w in utt_words if w.get("speaker") is not None]
        if utt.get("speaker") is not None:
            utt_spk = int(utt["speaker"])
        elif word_spks:
            utt_spk = max(set(word_spks), key=word_spks.count)
        else:
            utt_spk = 0

        if len(set(word_spks)) > 1:
            for s in _split_words_by_speaker(utt_words, utt_spk, fb_lang):
                s["index"] = len(segments)
                segments.append(s)
        else:
            final_spk = word_spks[0] if (utt.get("speaker") is None and word_spks) else utt_spk
            langs = _extract_word_languages(utt_words, fb_lang)
            segments.append(
                {
                    "index": len(segments),
                    "start": start,
                    "end": end,
                    "speaker": final_spk,
                    "speaker_label": f"Speaker {final_spk}",
                    "source_text": txt,
                    "detected_language": langs[0],
                    "detected_languages": langs,
                }
            )

    if not segments and channels:
        if ch_words:
            for s in _split_words_by_speaker(ch_words, 0, ch_lang):
                s["index"] = len(segments)
                segments.append(s)
        else:
            transcript = (ch_alt.get("transcript") or "").strip()
            if transcript:
                segments.append(
                    {
                        "index": 0,
                        "start": 0.0,
                        "end": 2.0,
                        "speaker": 0,
                        "speaker_label": "Speaker 0",
                        "source_text": transcript,
                        "detected_language": ch_lang,
                        "detected_languages": [ch_lang],
                    }
                )

    segments = _postprocess_segments(segments)
    unique_spks = sorted({s["speaker_label"] for s in segments})
    all_langs = sorted({lg for s in segments for lg in s.get("detected_languages", [])})
    print(f"[DUB_STT] detected_languages={all_langs} utterances={len(segments)} unique_speakers={unique_spks}", flush=True)
    return segments


def _compress_wav_to_mp3_bytes(wav_bytes: bytes) -> tuple[bytes, str]:
    """Compress 16 kHz mono WAV to 32 kbps MP3 (~8x smaller) for fast STT upload; fallback to WAV if unavailable."""
    if len(wav_bytes) < 64_000:
        return wav_bytes, "audio/wav"
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return wav_bytes, "audio/wav"
    try:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "wav",
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-b:a",
                "32k",
                "-f",
                "mp3",
                "pipe:1",
            ],
            input=wav_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
        )
        if res.returncode == 0 and len(res.stdout) > 512:
            return res.stdout, "audio/mpeg"
    except Exception:
        pass
    return wav_bytes, "audio/wav"


async def _call_deepgram_nova3(
    api_key: str,
    audio_bytes: bytes,
    language: str = "multi",
    content_type: Optional[str] = None,
) -> dict[str, Any]:
    params = {
        "model": "nova-3",
        "language": language,
        "diarize": "true",
        "utterances": "true",
        "smart_format": "true",
        "utt_split": "0.8",
    }
    payload_bytes = audio_bytes
    ctype = content_type
    if ctype is None:
        if audio_bytes[:4] == b"RIFF":
            payload_bytes, ctype = _compress_wav_to_mp3_bytes(audio_bytes)
        else:
            ctype = "audio/mpeg"
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": ctype,
    }
    resp: Optional[httpx.Response] = None
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        if attempt > 0:
            await asyncio.sleep(0.8 * (2 ** (attempt - 1)))
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                resp = await client.post(DEEPGRAM_LISTEN_URL, params=params, headers=headers, content=payload_bytes)
            if (resp.status_code in (408, 429) or resp.status_code >= 500) and attempt < 2:
                continue
            break
        except httpx.TimeoutException as exc:
            last_exc = exc
            if attempt >= 2:
                raise HTTPException(
                    status_code=504,
                    detail="Audio upload timed out while transcribing. Please retry — your prepared audio is saved.",
                ) from exc
        except (httpx.RemoteProtocolError, httpx.RequestError) as exc:
            last_exc = exc
            if attempt >= 2:
                raise HTTPException(
                    status_code=502,
                    detail="Transcription connection was interrupted. Please retry — your prepared audio is saved.",
                ) from exc

    if resp is None:
        raise HTTPException(
            status_code=502,
            detail="Transcription could not be completed. Please retry — your prepared audio is saved.",
        )

    if resp.status_code != 200:
        print(f"[DUB_STT] error status={resp.status_code} body={resp.text[:300]}", flush=True)
        if resp.status_code == 408:
            raise HTTPException(
                status_code=504,
                detail="Audio upload timed out while transcribing. Please retry — your prepared audio is saved.",
            )
        if resp.status_code in (401, 403):
            raise HTTPException(status_code=resp.status_code, detail="Speech API key was rejected. Please check Settings.")
        if resp.status_code == 429:
            raise HTTPException(status_code=429, detail="Transcription rate limit reached. Please wait a moment and retry.")
        raise HTTPException(
            status_code=502,
            detail="Speech transcription service encountered an error. Please retry — your prepared audio is saved.",
        )
    return resp.json()


async def _rescue_active_gaps(
    api_key: str,
    audio_wav_bytes: bytes,
    segments: list[dict[str, Any]],
    lang_code: str,
) -> list[dict[str, Any]]:
    """Slice any >=2.5s gap that still has vocal energy (>-35 dBFS) and run STT so short interjections are never missed."""
    import io

    try:
        with wave.open(io.BytesIO(audio_wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return segments

    if sr <= 0 or sw != 2 or not raw:
        return segments
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    total_dur = len(arr) / float(sr)

    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for seg in segments:
        if float(seg["start"]) - cursor >= 2.5:
            gaps.append((cursor, float(seg["start"])))
        cursor = max(cursor, float(seg["end"]))
    if total_dur - cursor >= 2.0:
        gaps.append((cursor, total_dur))

    if not gaps:
        return segments

    rescued: list[dict[str, Any]] = list(segments)
    max_spk = max((int(s.get("speaker", 0)) for s in segments), default=0)
    added = 0
    for gs, ge in gaps:
        sl_start = max(0.0, gs - 0.1)
        sl_end = min(total_dur, ge + 0.1)
        i0, i1 = int(sl_start * sr), int(sl_end * sr)
        sl = arr[i0:i1]
        if sl.size < int(sr * 0.5):
            continue
        rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(sl * sl) + 1e-12)) + 1e-12)
        if rms_db < -35.0:
            continue
        buf = io.BytesIO()
        pcm16 = np.clip(sl * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        try:
            raw_gap = await _call_deepgram_nova3(api_key, buf.getvalue(), language=lang_code)
            gap_segs = parse_deepgram_utterances(raw_gap, default_lang=lang_code)
            for gseg in gap_segs:
                ns = round(sl_start + float(gseg["start"]), 3)
                ne = round(sl_start + float(gseg["end"]), 3)
                if ns < gs - 0.05 or ne > ge + 0.15:
                    continue
                gseg["start"] = ns
                gseg["end"] = ne
                # Preserve distinct speaker if short interjection inside a gap
                if len(gap_segs) > 1 or (ne - ns) < 1.2:
                    gseg["speaker"] = max_spk + 1 if int(gseg.get("speaker", 0)) == 0 and added == 0 else int(gseg.get("speaker", 0))
                    gseg["speaker_label"] = f"Speaker {gseg['speaker']}"
                rescued.append(gseg)
                added += 1
        except Exception:
            continue

    if added:
        rescued = _postprocess_segments(rescued)
        print(f"[DUB_STT] gap_rescue added={added} -> total={len(rescued)} utts", flush=True)
    return rescued


async def transcribe_deepgram_nova3(api_key: str, audio_wav_bytes: bytes) -> list[dict[str, Any]]:
    """
    Call Deepgram Nova-3 prerecorded STT with multilingual auto-detect (language=multi).
    If Pass 1 shows a single dominant non-English language (>=80% of segments, not bilingual
    code-switching), automatically refine with language=<dominant_lang> and rescue any
    active vocal gaps so short interjections and proper nouns are never dropped.
    """
    raw_multi = await _call_deepgram_nova3(api_key, audio_wav_bytes, language="multi")
    segs_multi = parse_deepgram_utterances(raw_multi, default_lang="en")
    chosen_segs = segs_multi
    chosen_lang = "multi"
    if segs_multi:
        lang_counts: dict[str, int] = {}
        for s in segs_multi:
            lg = str(s.get("detected_language") or "en").lower()
            lang_counts[lg] = lang_counts.get(lg, 0) + 1
        top_lang, top_cnt = max(lang_counts.items(), key=lambda kv: kv[1])
        if top_lang not in ("en", "multi") and (top_cnt / len(segs_multi)) >= 0.80:
            try:
                raw_mono = await _call_deepgram_nova3(api_key, audio_wav_bytes, language=top_lang)
                segs_mono = parse_deepgram_utterances(raw_mono, default_lang=top_lang)
                if len(segs_mono) >= len(segs_multi):
                    print(f"[DUB_STT] refined dominant language={top_lang} ({len(segs_multi)} -> {len(segs_mono)} utts)", flush=True)
                    chosen_segs = segs_mono
                    chosen_lang = top_lang
            except Exception as exc:
                print(f"[DUB_STT] dominant language={top_lang} refinement skipped: {exc}", flush=True)
    if chosen_lang != "multi":
        chosen_segs = await _rescue_active_gaps(api_key, audio_wav_bytes, chosen_segs, chosen_lang)
    return chosen_segs


def _read_wav_mono_float(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    return samples, sr


def estimate_f0_hz_from_samples(samples: np.ndarray, sr: int) -> Optional[float]:
    """
    Estimate 35th-percentile fundamental frequency F0 (80-320 Hz bandpass) over voiced frames.
    Using p35 avoids upward bias from anime shouting and high-frequency BGM harmonics.
    """
    if samples.size < int(sr * 0.06):
        return None

    # Clean 80-320 Hz vocal bandpass via FFT
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    spec = np.fft.rfft(samples)
    spec[(freqs < 80.0) | (freqs > 320.0)] = 0.0
    bp = np.fft.irfft(spec, n=len(samples)).astype(np.float32)

    frame_len = int(sr * 0.04)
    hop_len = int(sr * 0.02)
    min_lag = max(1, int(sr / 320.0))
    max_lag = min(frame_len - 1, int(sr / 80.0))
    if max_lag <= min_lag:
        return None

    frame_rms = []
    for start in range(0, len(bp) - frame_len + 1, hop_len):
        fr = bp[start : start + frame_len]
        frame_rms.append(float(np.sqrt(np.mean(fr * fr) + 1e-12)))
    if not frame_rms:
        return None
    max_rms = max(frame_rms)
    if max_rms < 0.003:
        return None
    rms_thresh = max(0.003, max_rms * 0.2)

    f0_vals: list[float] = []
    for idx, start in enumerate(range(0, len(bp) - frame_len + 1, hop_len)):
        if frame_rms[idx] < rms_thresh:
            continue
        fr = bp[start : start + frame_len]
        fr = fr - np.mean(fr)
        energy = float(np.dot(fr, fr))
        if energy <= 1e-9:
            continue
        corr = np.correlate(fr, fr, mode="full")[frame_len - 1 :] / energy
        window = corr[min_lag : max_lag + 1]
        if window.size == 0:
            continue
        best_rel = int(np.argmax(window))
        if float(window[best_rel]) >= 0.45:
            lag = min_lag + best_rel
            f0_vals.append(float(sr) / float(lag))

    if not f0_vals:
        return None
    return round(float(np.percentile(f0_vals, 35)), 1)


def _acoustic_lean_for_f0(f0_p35: float) -> str:
    if f0_p35 < 175.0:
        return "male"
    if f0_p35 < 195.0:
        return "ambiguous"
    return "female"


def _bucket_for_gender_age_and_f0(
    gender: str,
    age_group: str,
    f0_p35: float,
) -> tuple[str, list[str]]:
    ag = (age_group or "").strip().lower()
    if ag == "child":
        return "bright_female", BRIGHT_FEMALE_VOICES
    if gender == "female":
        if f0_p35 >= 215.0 or (ag == "teen" and f0_p35 >= 200.0):
            return "bright_female", BRIGHT_FEMALE_VOICES
        return "warm_female", WARM_FEMALE_VOICES
    # Male voices: teen / young_adult -> MID_MALE; adult / elder or deep F0 -> DEEP_MALE
    if ag in ("teen", "young_adult") and f0_p35 >= 115.0:
        return "mid_male", MID_MALE_VOICES
    if ag in ("adult", "elder") or f0_p35 < 120.0:
        return "deep_male", DEEP_MALE_VOICES
    return "mid_male", MID_MALE_VOICES


def assign_voices_from_profiles(profiles: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Assign distinct Deepgram Flux voices matching confirmed gender, age_group, and F0 pitch tier."""
    bucket_usage: dict[str, int] = {}
    for spk_label in sorted(profiles.keys()):
        prof = profiles[spk_label]
        f0 = float(prof.get("median_f0_hz") or 145.0)
        gender = prof.get("inferred_gender") or ("male" if f0 < 185.0 else "female")
        if gender not in ("male", "female"):
            gender = "male" if f0 < 185.0 else "female"
        prof["inferred_gender"] = gender
        age_group = str(prof.get("age_group") or "").strip().lower()
        if age_group not in ("child", "teen", "young_adult", "adult", "elder"):
            if f0 >= 245.0:
                age_group = "child"
            elif gender == "female" and f0 >= 215.0:
                age_group = "teen"
            elif gender == "male" and f0 >= 120.0:
                age_group = "young_adult"
            else:
                age_group = "adult"
        prof["age_group"] = age_group
        if not prof.get("archetype"):
            prof["archetype"] = f"{age_group.replace('_', ' ')} {gender}"
        bucket_key, voice_pool = _bucket_for_gender_age_and_f0(gender, age_group, f0)
        idx = bucket_usage.get(bucket_key, 0)
        bucket_usage[bucket_key] = idx + 1
        chosen = voice_pool[idx % len(voice_pool)]
        # Guard against ever assigning a male voice to a female speaker or vice versa
        if gender == "female" and chosen not in (*WARM_FEMALE_VOICES, *BRIGHT_FEMALE_VOICES):
            chosen = WARM_FEMALE_VOICES[idx % len(WARM_FEMALE_VOICES)]
        elif gender == "male" and chosen not in (*DEEP_MALE_VOICES, *MID_MALE_VOICES):
            chosen = MID_MALE_VOICES[idx % len(MID_MALE_VOICES)]
        prof["voice_id"] = chosen
    return profiles


def estimate_speaker_f0_and_assign_voices(
    source_wav: Path,
    segments: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Estimate each speaker's 35th-percentile F0 from untouched source audio and assign initial pitch-matched voices."""
    samples, sr = _read_wav_mono_float(source_wav)
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for seg in segments:
        by_speaker.setdefault(seg["speaker_label"], []).append(seg)

    profiles: dict[str, dict[str, Any]] = {}
    for spk_label, spk_segs in by_speaker.items():
        chunks = []
        for s in spk_segs:
            i0 = max(0, int(float(s["start"]) * sr))
            i1 = min(len(samples), int(float(s["end"]) * sr))
            if i1 > i0:
                chunks.append(samples[i0:i1])
        merged = np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)
        f0 = estimate_f0_hz_from_samples(merged, sr) or 145.0
        lean = _acoustic_lean_for_f0(f0)
        init_gender = "male" if lean in ("male", "ambiguous") and f0 < 185.0 else "female"
        if lean == "male":
            init_gender = "male"
        elif lean == "female":
            init_gender = "female"
        profiles[spk_label] = {
            "speaker_label": spk_label,
            "voice_id": "flux-jordan-en",
            "median_f0_hz": f0,
            "acoustic_lean": lean,
            "inferred_gender": init_gender,
            "age_group": "young_adult" if (init_gender == "male" and f0 >= 120.0) else ("teen" if (init_gender == "female" and f0 >= 215.0) else "adult"),
            "archetype": "speaker",
        }

    assign_voices_from_profiles(profiles)
    print(f"[DUB_PITCH] speaker_profiles={profiles}", flush=True)
    return profiles


async def confirm_speaker_genders_with_gemini(
    api_key: str,
    profiles: dict[str, dict[str, Any]],
    segments: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Confirm each speaker's gender using BOTH acoustic F0_p35 and dialogue/pronoun clues."""
    if not profiles or not segments:
        return profiles

    by_spk: dict[str, list[str]] = {}
    for s in segments:
        by_spk.setdefault(s["speaker_label"], []).append(str(s.get("source_text") or "").strip())

    lines = []
    for lbl in sorted(profiles.keys()):
        p = profiles[lbl]
        samples_txt = " | ".join(x for x in by_spk.get(lbl, [])[:8] if x)
        lines.append(
            f"{lbl} (f0_p35={p['median_f0_hz']}Hz, acoustic_lean={p.get('acoustic_lean', p['inferred_gender'])}): {samples_txt}"
        )

    prompt = (
        "Classify each speaker's casting profile for voice dubbing using BOTH their vocal pitch (f0_p35) "
        "AND linguistic/dialogue clues (e.g., Japanese masculine pronouns like 俺/僕/わし/お前 -> male; "
        "high-pitched child/young-girl speech -> female/child; respectful elder tone -> elder).\n"
        "For each speaker, return a JSON object mapping speaker label to:\n"
        '  {"gender": "male"|"female", "age_group": "child"|"teen"|"young_adult"|"adult"|"elder", "archetype": "2-4 word role"}\n'
        "Return ONLY valid JSON.\n\n"
        + "\n".join(lines)
    )
    try:
        raw, _, _ = await gemini_service.generate_with_fallback(
            api_key=api_key,
            contents=prompt,
            page_number=1,
            dims="dub_gender",
            raw_text_len=len(prompt),
        )
        txt = (raw or "").strip()
        # Strip markdown fences if present
        if txt.startswith("```"):
            txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt).strip()
        parsed_json: Any = None
        if txt.startswith("{"):
            try:
                parsed_json = json.loads(txt)
            except Exception:
                parsed_json = None
        if isinstance(parsed_json, dict):
            for k, val in parsed_json.items():
                num = re.search(r"\d+", str(k))
                if not num or not isinstance(val, dict):
                    continue
                key = f"Speaker {num.group(0)}"
                if key not in profiles:
                    continue
                g = str(val.get("gender") or "").strip().lower()
                if g in ("male", "female"):
                    profiles[key]["inferred_gender"] = g
                ag = str(val.get("age_group") or "").strip().lower()
                if ag in ("child", "teen", "young_adult", "adult", "elder"):
                    profiles[key]["age_group"] = ag
                arch = str(val.get("archetype") or "").strip()
                if arch:
                    profiles[key]["archetype"] = arch[:48]
        else:
            for line in txt.splitlines():
                m = re.match(r"^\s*(Speaker\s+\d+)\s*:\s*(male|female)\b", line, re.IGNORECASE)
                if m:
                    num = re.search(r"\d+", m.group(1))
                    if num:
                        key = f"Speaker {num.group(0)}"
                        if key in profiles:
                            profiles[key]["inferred_gender"] = m.group(2).lower()
        assign_voices_from_profiles(profiles)
        print(f"[DUB_GENDER_CONFIRMED] speaker_profiles={profiles}", flush=True)
    except Exception as exc:
        print(f"[DUB_GENDER_CONFIRMED] fallback to acoustic lean: {exc}", flush=True)
    return profiles


def snap_segments_to_vocal_onset(
    vocals_wav: Path,
    segments: list[dict[str, Any]],
    window_ms: int = 150,
) -> list[dict[str, Any]]:
    """
    Gently snap each segment's start time to local RMS vocal onset (+-150 ms search on isolated vocals)
    so dubbed dialogue hits closer to when mouths actually open.
    """
    if not segments or not vocals_wav.is_file():
        return segments
    samples, sr = _read_wav_mono_float(vocals_wav)
    if samples.size == 0:
        return segments
    total_dur = len(samples) / float(sr)
    win_sec = max(0.02, window_ms / 1000.0)
    frame_len = max(1, int(sr * 0.015))
    hop_len = max(1, int(sr * 0.005))

    prev_end = 0.0
    for seg in segments:
        old_start = float(seg["start"])
        end_sec = float(seg["end"])
        lo = max(prev_end + 0.01 if prev_end > 0 else 0.0, old_start - win_sec)
        hi = min(total_dur - 0.1, end_sec - 0.15, old_start + win_sec)
        if hi <= lo:
            seg["onset_snap_ms"] = 0.0
            prev_end = end_sec
            continue
        i0 = int(lo * sr)
        i1 = int(hi * sr)
        sl = samples[i0:i1]
        if sl.size < frame_len:
            seg["onset_snap_ms"] = 0.0
            prev_end = end_sec
            continue
        rms_vals = [
            float(np.sqrt(np.mean(sl[p : p + frame_len] ** 2) + 1e-12))
            for p in range(0, len(sl) - frame_len + 1, hop_len)
        ]
        peak_rms = max(rms_vals) if rms_vals else 0.0
        if peak_rms < 0.004:
            seg["onset_snap_ms"] = 0.0
            prev_end = end_sec
            continue
        thresh = max(0.004, peak_rms * 0.22)
        onset_idx = next((idx for idx, v in enumerate(rms_vals) if v >= thresh), 0)
        new_start = round(lo + (onset_idx * hop_len) / float(sr), 3)
        seg["start"] = new_start
        seg["onset_snap_ms"] = round((new_start - old_start) * 1000.0, 1)
        prev_end = end_sec
    return segments


def _measure_active_rms_and_peak_db(samples: np.ndarray, sr: int) -> tuple[float, float]:
    """Compute active-speech RMS dBFS (ignoring silence frames) and peak dBFS."""
    if samples.size == 0:
        return -34.0, -34.0
    peak = float(np.max(np.abs(samples)))
    peak_db = round(float(20.0 * np.log10(peak + 1e-9)), 2)

    frame_len = max(1, int(sr * 0.05))
    rms_list: list[float] = []
    for start in range(0, max(1, len(samples) - frame_len + 1), frame_len):
        fr = samples[start : start + frame_len]
        rms_list.append(float(np.sqrt(np.mean(fr * fr) + 1e-12)))
    if not rms_list:
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        return round(max(-60.0, float(20.0 * np.log10(rms + 1e-9))), 2), peak_db

    max_fr_rms = max(rms_list)
    thresh = max(0.002, max_fr_rms * 0.18)
    active = [r for r in rms_list if r >= thresh]
    avg_rms = float(np.sqrt(np.mean(np.square(active)))) if active else max_fr_rms
    rms_db = round(max(-60.0, min(-1.0, float(20.0 * np.log10(avg_rms + 1e-9)))), 2)
    return rms_db, peak_db


def compute_segment_orig_rms_db(
    source_wav: Path,
    segments: list[dict[str, Any]],
) -> tuple[list[float], float]:
    """Measure untouched source RMS dBFS per segment and compute 85th-percentile foreground reference."""
    samples, sr = _read_wav_mono_float(source_wav)
    seg_dbs: list[float] = []
    for s in segments:
        i0 = max(0, int(float(s["start"]) * sr))
        i1 = min(len(samples), int(float(s["end"]) * sr))
        sl = samples[i0:i1]
        rms_db, _ = _measure_active_rms_and_peak_db(sl, sr)
        seg_dbs.append(rms_db)
    valid = [d for d in seg_dbs if d > -55.0]
    clip_ref_db = round(float(np.percentile(valid, 85)), 2) if valid else -18.0
    return seg_dbs, clip_ref_db


def extract_speaker_reference_clips(
    source_wav: Path,
    segments: list[dict[str, Any]],
    ref_path_fn: Any,
) -> dict[int, Path]:
    """Slice one clean 3.5-5.0s continuous reference WAV clip per detected speaker (never >5s)."""
    by_speaker: dict[int, list[dict[str, Any]]] = {}
    for seg in segments:
        by_speaker.setdefault(int(seg["speaker"]), []).append(seg)

    ffmpeg_bin = _get_ffmpeg_bin()
    speaker_refs: dict[int, Path] = {}
    for spk_idx, spk_segs in by_speaker.items():
        ideal = [s for s in spk_segs if 3.5 <= (s["end"] - s["start"]) <= 5.0]
        if ideal:
            chosen = max(ideal, key=lambda s: s["end"] - s["start"])
            clip_start = float(chosen["start"])
            clip_dur = min(5.0, max(3.5, float(chosen["end"]) - clip_start))
        else:
            chosen = max(spk_segs, key=lambda s: s["end"] - s["start"])
            clip_start = float(chosen["start"])
            clip_dur = min(5.0, max(1.0, float(chosen["end"]) - clip_start))
        out_path: Path = ref_path_fn(spk_idx)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{clip_start:.3f}",
                "-t",
                f"{clip_dur:.3f}",
                "-i",
                str(source_wav),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "pcm_s16le",
                str(out_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if res.returncode == 0 and out_path.is_file():
            speaker_refs[spk_idx] = out_path
    return speaker_refs


def sanitize_dubbed_line(text: str) -> str:
    """Strip any accidental echoed speaker/index/metadata prefix from LLM translation output."""
    cleaned = (text or "").strip().strip('"').strip("'").strip()
    for _ in range(3):
        prev = cleaned
        cleaned = re.sub(r"^\s*\[\d+\]\s*", "", cleaned)
        cleaned = re.sub(r"^\s*\(?Speaker\s*\d+[^)\n]*\)?\s*[:\-]\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^\s*\([^)\n]*langs=[^)\n]*\)\s*[:\-]?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.strip()
        if cleaned == prev:
            break
    return cleaned


async def adapt_dubbing_line(
    api_key: str,
    source_text: str,
    target_language: str,
    slot_duration_sec: float,
    speaker_label: str,
    source_language: str = "en",
    detected_languages: Optional[list[str]] = None,
    prev_context: Optional[list[str]] = None,
    next_context: Optional[list[str]] = None,
    tone_brief: Optional[str] = None,
    user_instruction: Optional[str] = None,
    previous_text: Optional[str] = None,
    page_number: int = 1,
) -> tuple[str, str]:
    """Context-aware translation/adaptation preserving 100% of meaning and handling code-switched speech."""
    clean_src = source_text.strip()
    langs = [x.lower() for x in (detected_languages or [source_language or "en"]) if x]
    all_english = all(lg.startswith("en") for lg in langs) if langs else True
    tgt_lang = target_language.strip().upper()
    has_brief = bool(tone_brief and tone_brief.strip())
    has_instr = bool(user_instruction and user_instruction.strip())

    if all_english and tgt_lang == "EN" and not has_brief and not has_instr:
        return clean_src, "preserved_en"

    lang_label = LANG_NAMES.get(tgt_lang, "English")
    target_words = max(4, int(round(slot_duration_sec * 2.7)))
    brief_line = f"Style brief: {tone_brief.strip()}\n" if has_brief else ""
    instr_line = f"USER EDIT INSTRUCTION (HIGHEST PRIORITY): {user_instruction.strip()}\n" if has_instr else ""
    prev_edit_line = (
        f"Previous dubbed line: {previous_text.strip()}\n"
        if previous_text and previous_text.strip() and has_instr
        else ""
    )

    ctx_lines: list[str] = []
    if prev_context:
        ctx_lines.append("Previous lines (CONTEXT ONLY - DO NOT TRANSLATE OR REPEAT): " + " | ".join(prev_context))
    if next_context:
        ctx_lines.append("Following lines (CONTEXT ONLY - DO NOT TRANSLATE OR REPEAT): " + " | ".join(next_context))
    ctx_block = ("\n".join(ctx_lines) + "\n") if ctx_lines else ""

    prompt = (
        f"You are a professional ADR / video dubbing translator and script adapter.\n"
        f"Source language(s): {', '.join(langs)} -> Target language: {lang_label} ({tgt_lang}).\n"
        f"Target word budget: ~{target_words} spoken words.\n"
        f"{brief_line}{instr_line}{prev_edit_line}{ctx_block}"
        "Rules:\n"
        "- The source transcript comes from automatic speech recognition over video/BGM and may contain phonetic/homophone errors "
        "(especially in Japanese/Hindi/anime names and terms). Silently infer the intended words from surrounding lines before translating.\n"
        "- PRESERVE 100% OF THE ORIGINAL MEANING, facts, and key clauses—NEVER drop or summarize away clauses.\n"
        f"- Translate ONLY the Target utterance below into fluent, natural spoken {lang_label} (do NOT repeat context lines).\n"
        "- If the utterance is mixed-language / code-switched (e.g., Hinglish, Spanglish, mixed French/English), translate the whole thought seamlessly.\n"
        "- Output ONLY the spoken line ready for TTS (no quotes, no speaker prefix, no markdown, no stage directions).\n\n"
        f"Target utterance: {clean_src}"
    )
    text, model_used, _ = await gemini_service.generate_with_fallback(
        api_key=api_key,
        contents=prompt,
        page_number=page_number,
        dims="dub_line",
        raw_text_len=len(clean_src),
    )
    cleaned = sanitize_dubbed_line(text)
    return (cleaned or clean_src), model_used


async def adapt_dubbing_batch(
    api_key: str,
    items: list[dict[str, Any]],
    target_language: str,
    tone_brief: Optional[str] = None,
) -> list[str]:
    """
    Batch-translate/adapt up to ~20 utterances in a single Gemini call (with clean [INDEX] lines only),
    preserving 100% of meaning, repairing ASR homophones, and stripping any echoed metadata.
    """
    if not items:
        return []
    tgt_lang = target_language.strip().upper()
    has_brief = bool(tone_brief and tone_brief.strip())
    lang_label = LANG_NAMES.get(tgt_lang, "English")

    results: list[Optional[str]] = [None] * len(items)
    to_translate: list[tuple[int, dict[str, Any]]] = []
    for pos, it in enumerate(items):
        langs = [x.lower() for x in (it.get("detected_languages") or [it.get("detected_language") or "en"]) if x]
        if all(lg.startswith("en") for lg in langs) and tgt_lang == "EN" and not has_brief:
            results[pos] = str(it["source_text"]).strip()
        else:
            to_translate.append((pos, it))

    if not to_translate:
        return [r or "" for r in results]

    brief_line = f"Style brief: {tone_brief.strip()}\n" if has_brief else ""
    hints_block = []
    lines_block = []
    for pos, it in to_translate:
        slot_sec = max(0.5, float(it["end"]) - float(it["start"]))
        max_w = max(4, int(round(slot_sec * 2.7)))
        hints_block.append(f"[{pos}] {it['speaker_label']}, ~{max_w} words max")
        lines_block.append(f"[{pos}] {str(it['source_text']).strip()}")

    prompt = (
        f"You are a professional ADR / video dubbing translator.\n"
        f"Target language: {lang_label} ({tgt_lang}).\n"
        f"{brief_line}"
        "METADATA HINTS (DO NOT ECHO IN OUTPUT):\n"
        + "\n".join(hints_block)
        + "\n\nRules:\n"
        "- The source transcript comes from automatic speech recognition over video/BGM and may contain phonetic/homophone errors "
        "(especially in Japanese/Hindi/anime names and terms). Silently infer the intended words from surrounding lines before translating.\n"
        f"- Translate EVERY numbered line below into fluent, natural spoken {lang_label}, using neighboring lines for context.\n"
        "- PRESERVE 100% OF THE ORIGINAL MEANING, facts, and key clauses—NEVER drop details.\n"
        "- Handle mixed-language / code-switched utterances (e.g., Hinglish, Spanglish) seamlessly.\n"
        "- Output ONLY lines in the exact format `[INDEX] <translated spoken text>` with ZERO speaker labels, ZERO metadata, and ZERO quotes.\n\n"
        "LINES TO TRANSLATE:\n"
        + "\n".join(lines_block)
    )
    raw_resp, _, _ = await gemini_service.generate_with_fallback(
        api_key=api_key,
        contents=prompt,
        page_number=to_translate[0][0] + 1,
        dims="dub_batch",
        raw_text_len=sum(len(str(it["source_text"])) for _, it in to_translate),
    )

    for line in (raw_resp or "").splitlines():
        m = re.match(r"^\s*\[(\d+)\]\s*(.+?)\s*$", line)
        if m:
            idx = int(m.group(1))
            if 0 <= idx < len(items):
                val = sanitize_dubbed_line(m.group(2))
                if val and not re.match(r"^\s*\(?Speaker\s*\d+", val, re.IGNORECASE):
                    results[idx] = val

    # Fallback per-line only for any index missing from batch response
    for pos, it in to_translate:
        if not results[pos]:
            slot_sec = max(0.5, float(it["end"]) - float(it["start"]))
            prev_ctx = [str(items[j]["source_text"]) for j in range(max(0, pos - 2), pos)]
            next_ctx = [str(items[j]["source_text"]) for j in range(pos + 1, min(len(items), pos + 3))]
            val, _ = await adapt_dubbing_line(
                api_key=api_key,
                source_text=str(it["source_text"]),
                target_language=target_language,
                slot_duration_sec=slot_sec,
                speaker_label=it["speaker_label"],
                source_language=it.get("detected_language", "en"),
                detected_languages=it.get("detected_languages"),
                prev_context=prev_ctx,
                next_context=next_ctx,
                tone_brief=tone_brief,
                page_number=pos + 1,
            )
            results[pos] = sanitize_dubbed_line(val) or str(it["source_text"]).strip()

    return [r or str(items[i]["source_text"]).strip() for i, r in enumerate(results)]


def _trim_tts_silence_42db(samples: np.ndarray, sr: int, pad_ms: int = 15) -> np.ndarray:
    """Trim leading and trailing silence below -42 dBFS with a 15 ms safety pad."""
    if samples.size == 0:
        return samples
    thresh = 10.0 ** (-42.0 / 20.0)  # ~0.00794
    active = np.where(np.abs(samples) >= thresh)[0]
    if active.size == 0:
        return samples
    pad = int(sr * (pad_ms / 1000.0))
    i0 = max(0, int(active[0]) - pad)
    i1 = min(samples.size, int(active[-1]) + pad + 1)
    trimmed = samples[i0:i1]
    return trimmed if trimmed.size >= int(sr * 0.05) else samples


def build_ducking_mix_filter(dur_str: str, fade_out_filter: str = "", bg_base_volume: float = 0.35) -> str:
    """Build automatic sidechain-ducked broadcast mix filtergraph (no manual bg mix needed)."""
    return (
        f"[2:a]aresample=24000,aformat=channel_layouts=stereo,volume={bg_base_volume:.2f},"
        f"apad=whole_dur={dur_str},atrim=0:{dur_str}[bg_pre];"
        f"[1:a]aresample=24000,aformat=channel_layouts=stereo,loudnorm=I=-14:TP=-1.5:LRA=11,"
        f"apad=whole_dur={dur_str},atrim=0:{dur_str},asplit[fg][fg_sc];"
        "[bg_pre][fg_sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[bg_ducked];"
        "[bg_ducked][fg]amix=inputs=2:duration=first:normalize=0,"
        f"alimiter=limit=0.95,apad=whole_dur={dur_str},atrim=0:{dur_str}{fade_out_filter}[aout]"
    )


def fit_segment_audio_to_slot(
    seg_wav: Path,
    fitted_wav: Path,
    slot_sec: float,
    orig_rms_db: Optional[float] = None,
    clip_ref_db: Optional[float] = None,
) -> tuple[float, float, float, float, bool]:
    """
    Trim TTS lead/trail silence (-40dB + 10ms fade-in/out), normalize to 24 kHz mono,
    match original segment dB + distance EQ, and fit overrun via smooth atempo (<= 1.30x).
    Returns (fitted_dur_sec, applied_tempo, dub_rms_db_after, gain_db, distance_eq).
    """
    ffmpeg_bin = _get_ffmpeg_bin()
    samples, sr = _read_wav_mono_float(seg_wav)
    trimmed = _trim_tts_silence_42db(samples, sr, pad_ms=15)
    trimmed_tmp = fitted_wav.with_name(f"{fitted_wav.stem}_trim.wav")
    trimmed_tmp.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(trimmed * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(trimmed_tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    actual_dur = video_service.probe_media_duration(trimmed_tmp) or (len(trimmed) / float(sr)) or 1.0
    dub_rms_db, dub_peak_db = _measure_active_rms_and_peak_db(trimmed, sr)

    base_filters: list[str] = [
        "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-40dB",
        "areverse",
        "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-40dB",
        "areverse",
        "afade=t=in:st=0:d=0.010",
    ]
    distance_eq = False
    gain_db = 0.0

    if orig_rms_db is not None and dub_rms_db >= -50.0:
        target_db = max(-34.0, min(-6.0, float(orig_rms_db)))
        raw_gain = target_db - dub_rms_db
        max_safe_gain = -1.0 - dub_peak_db
        clamped_gain = max(-24.0, min(12.0, min(raw_gain, max_safe_gain)))
        gain_db = round(clamped_gain, 2)
        if clip_ref_db is not None and orig_rms_db <= (clip_ref_db - 6.0):
            distance_eq = True
            base_filters.append("highpass=f=220,lowpass=f=4500")
        if abs(gain_db) >= 0.25:
            base_filters.append(f"volume={gain_db:.2f}dB")

    applied_tempo = 1.0
    stretch_filter_rb = None
    stretch_filter_at = None
    if slot_sec > 0.35 and actual_dur > slot_sec * 1.03:
        ratio = actual_dur / slot_sec
        applied_tempo = round(max(0.90, min(1.30, ratio)), 3)
        stretch_filter_rb = f"rubberband=tempo={applied_tempo:.3f}"
        stretch_filter_at = f"atempo={applied_tempo:.3f}"

    def _run_fit(stretch_flt: Optional[str]) -> subprocess.CompletedProcess[bytes]:
        flts = list(base_filters)
        if stretch_flt:
            flts.append(stretch_flt)
        flts.append("aresample=24000")
        return subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(trimmed_tmp),
                "-af",
                ",".join(flts),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "pcm_s16le",
                str(fitted_wav),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    res = _run_fit(stretch_filter_rb)
    if res.returncode != 0 and stretch_filter_at:
        res = _run_fit(stretch_filter_at)
    trimmed_tmp.unlink(missing_ok=True)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()[-500:]
        raise HTTPException(status_code=500, detail=f"FFmpeg segment timing/dB fit failed: {err}")

    fitted_samples, fitted_sr = _read_wav_mono_float(fitted_wav)
    dub_rms_after, _ = _measure_active_rms_and_peak_db(fitted_samples, fitted_sr)
    fitted_dur = video_service.probe_media_duration(fitted_wav) or actual_dur
    return fitted_dur, applied_tempo, dub_rms_after, gain_db, distance_eq


def trim_video_clip(src_video: Path, dst_video: Path, start_sec: float, end_sec: float) -> float:
    """Trim source video to [start_sec, end_sec] cleanly before separation/STT/dubbing."""
    ffmpeg_bin = _get_ffmpeg_bin()
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    st = max(0.0, float(start_sec))
    en = max(st + 0.5, float(end_sec))
    _run_subprocess(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{st:.3f}",
            "-to",
            f"{en:.3f}",
            "-i",
            str(src_video),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(dst_video),
        ],
        "FFmpeg clip trim failed",
    )
    return video_service.probe_media_duration(dst_video) or (en - st)


def build_final_dubbed_video(
    source_video: Path,
    segment_items: list[dict[str, Any]],
    final_out: Path,
    work_dir: Path,
    bg_volume: float = 0.12,
    has_source_audio: bool = True,
    clip_ref_db: Optional[float] = None,
    no_vocals_wav: Optional[Path] = None,
    subtitle_ass_path: Optional[Path] = None,
) -> float:
    """
    Zero-bleed Broadcast Mix Bus:
    Align TTS-trimmed, dB/distance-matched segment WAVs onto exact timestamps,
    duck stems/no_vocals.wav ONLY during active speech, finish with loudnorm=I=-14:TP=-1.5:LRA=11,
    and mux with original video (NEVER mixing source_audio.wav / [0:a]).
    """
    if not segment_items:
        raise HTTPException(status_code=400, detail="No dubbed segments available to build video.")

    ffmpeg_bin = _get_ffmpeg_bin()
    fitted_items: list[tuple[float, Path]] = []

    for idx, item in enumerate(segment_items):
        raw_wav = Path(item["wav_path"])
        if not raw_wav.is_file():
            continue
        start_sec = float(item["start_sec"])
        end_sec = float(item["end_sec"])
        next_start = float(segment_items[idx + 1]["start_sec"]) if idx + 1 < len(segment_items) else end_sec + 1.5
        max_slot = max(0.35, min((end_sec - start_sec) + 0.25, max(end_sec - start_sec, next_start - start_sec - 0.06)))
        fitted_path = work_dir / f"fitted_{idx:04d}.wav"
        fitted_dur, applied_tempo, dub_after, gain_db, dist_eq = fit_segment_audio_to_slot(
            raw_wav,
            fitted_path,
            max_slot,
            orig_rms_db=item.get("orig_rms_db"),
            clip_ref_db=clip_ref_db,
        )
        item["atempo"] = applied_tempo
        item["dub_rms_db_after"] = dub_after
        item["gain_db"] = gain_db
        item["distance_eq"] = dist_eq
        item["fitted_start_sec"] = start_sec
        item["fitted_end_sec"] = start_sec + float(fitted_dur or max_slot)
        fitted_items.append((start_sec, fitted_path))

    if subtitle_ass_path is not None and any(it.get("text") for it in segment_items):
        from app.services import subtitle_service

        fitted_sub_items = [
            {
                "start_sec": float(it.get("fitted_start_sec", it["start_sec"])),
                "end_sec": float(it.get("fitted_end_sec", it["end_sec"])),
                "text": str(it.get("text") or ""),
            }
            for it in segment_items
            if it.get("text")
        ]
        cues = subtitle_service.build_proportional_cues(fitted_sub_items, max_chars_per_line=40)
        if cues:
            subtitle_service.write_ass_file(cues, subtitle_ass_path)

    if not fitted_items:
        raise HTTPException(status_code=400, detail="No valid dubbed audio files found.")

    dub_track = work_dir / "dub_track_24k.wav"
    cmd: list[str] = [ffmpeg_bin, "-y"]
    filter_parts: list[str] = []
    mix_labels: list[str] = []
    for i, (st_sec, fpath) in enumerate(fitted_items):
        cmd.extend(["-i", str(fpath)])
        delay_ms = max(0, int(round(st_sec * 1000)))
        lbl = f"d{i}"
        filter_parts.append(f"[{i}:a]adelay={delay_ms}|{delay_ms}[{lbl}]")
        mix_labels.append(f"[{lbl}]")

    if len(mix_labels) == 1:
        filter_parts.append(f"{mix_labels[0]}aresample=24000[dub]")
    else:
        filter_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0,aresample=24000[dub]"
        )

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[dub]", "-ac", "1", "-ar", "24000", str(dub_track)])
    _run_subprocess(cmd, "FFmpeg dub track mix failed")

    # HARD RULE: Never pass source_audio.wav or [0:a] into final mux—only dub_track + stems/no_vocals.wav
    # Exact Duration Lock: pad/trim mix bus explicitly to source_duration (no -shortest cutting audio early!)
    source_duration = video_service.probe_media_duration(source_video) or max(
        (float(item["end_sec"]) for item in segment_items), default=1.0
    )
    dur_val = max(0.5, float(source_duration))
    dur_str = f"{dur_val:.3f}"
    fade_out_filter = f",afade=t=out:st={max(0.0, dur_val - 0.05):.3f}:d=0.05" if dur_val > 0.25 else ""
    bg = max(0.0, min(0.25, float(bg_volume)))
    video_codec_args: list[str]
    if subtitle_ass_path is not None and subtitle_ass_path.is_file():
        from app.services import subtitle_service

        video_codec_args = [
            "-vf",
            subtitle_service.ffmpeg_ass_filter(subtitle_ass_path),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
        ]
    else:
        video_codec_args = ["-c:v", "copy"]

    if no_vocals_wav is not None and no_vocals_wav.is_file():
        mux_cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(source_video),
            "-i",
            str(dub_track),
            "-i",
            str(no_vocals_wav),
            "-filter_complex",
            build_ducking_mix_filter(dur_str, fade_out_filter, bg_base_volume=0.35),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            *video_codec_args,
            "-c:a",
            "aac",
            "-ar",
            "24000",
            "-b:a",
            "160k",
            "-t",
            dur_str,
            "-movflags",
            "+faststart",
            str(final_out),
        ]
    else:
        mux_cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(source_video),
            "-i",
            str(dub_track),
            "-filter_complex",
            (
                f"[1:a]aresample=24000,aformat=channel_layouts=stereo,"
                f"loudnorm=I=-14:TP=-1.5:LRA=11,apad=whole_dur={dur_str},atrim=0:{dur_str}{fade_out_filter}[aout]"
            ),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            *video_codec_args,
            "-c:a",
            "aac",
            "-ar",
            "24000",
            "-b:a",
            "160k",
            "-t",
            dur_str,
            "-movflags",
            "+faststart",
            str(final_out),
        ]
    _run_subprocess(mux_cmd, "FFmpeg final video mux failed")
    return video_service.probe_media_duration(final_out) or 0.0
