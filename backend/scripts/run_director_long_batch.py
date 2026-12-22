"""Long-video (~6 min) Gemini Scene-Director v2 batch runner.

Runs stem separation (reusing cached stems if present), 60s-chunked Gemini 2.5 Flash
audio scene-director analysis with straightforward tone guard + ending speaker continuity,
2-pass measure-then-tighten Deepgram Flux TTS, zero-bleed FFmpeg mux, .srt export, and
deterministic QA (qa_dub_local.py).

Usage:
  python backend/scripts/run_director_long_batch.py
"""

import asyncio
import io
import json
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
SCRIPTS_ROOT = REPO_ROOT / "backend" / "scripts"
sys.path.insert(0, str(BACKEND_ROOT))
sys.path.insert(0, str(SCRIPTS_ROOT))

import qa_dub_local
from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal
from app.models.entities import UserIntegration
from app.services import deepgram_service, dubbing_service, separation_service, video_service

ROLE_VOICE_POOLS: dict[str, list[str]] = {
    "young_female": ["flux-kelsey-en", "flux-priya-en"],
    "child": ["flux-kelsey-en", "flux-priya-en"],
    "adult_female": ["flux-elise-en", "flux-meena-en", "flux-sharon-en"],
    "narrator_female": ["flux-elise-en", "flux-meena-en"],
    "young_male": ["flux-wade-en", "flux-naveen-en", "flux-tanner-en"],
    "adult_male": ["flux-conor-en", "flux-cliff-en"],
    "narrator_male": ["flux-cliff-en", "flux-conor-en"],
}

FEMALE_REACTION_TOKENS = ("yes", "yeah", "okay", "ok", "got it", "right", "はい", "うん", "わかった")

GEMINI_AUDIO_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
)
_LAST_GEMINI_CALL_TS = 0.0
_EXHAUSTED_RPD_MODELS: set[str] = set()


def _pace_gemini_rpm(min_spacing_sec: float = 4.6) -> None:
    """Enforce >= 4.6s spacing between Gemini calls (<= 13 RPM, safely below 15 RPM)."""
    global _LAST_GEMINI_CALL_TS
    now = time.monotonic()
    wait = min_spacing_sec - (now - _LAST_GEMINI_CALL_TS)
    if wait > 0:
        time.sleep(wait)
    _LAST_GEMINI_CALL_TS = time.monotonic()


def _gemini_client(gemini_key: str, timeout_ms: int = 45_000) -> genai.Client:
    return genai.Client(
        api_key=gemini_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def _fmt_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _trimmed_wav_dur(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    trimmed = dubbing_service._trim_tts_silence_42db(arr, sr, pad_ms=15)
    return round(len(trimmed) / float(sr), 3)


def auto_assign_distinct_voice(spk: dict[str, Any], used_voices: set[str]) -> str:
    role = str(spk.get("suggested_tts_role") or "").strip().lower()
    gender = str(spk.get("gender") or "").strip().lower()
    age = str(spk.get("age_group") or "").strip().lower()
    is_narr = bool(spk.get("is_narrator"))

    if gender in ("female", "child") or age == "child":
        if role not in ("young_female", "child", "adult_female", "narrator_female"):
            role = "child" if age == "child" else ("young_female" if age in ("teen", "young_adult") else ("narrator_female" if is_narr else "adult_female"))
    elif role not in ROLE_VOICE_POOLS:
        role = "narrator_male" if is_narr else ("young_male" if age in ("teen", "young_adult") else "adult_male")

    pool = ROLE_VOICE_POOLS.get(role, ROLE_VOICE_POOLS["adult_male"])
    for cand in pool:
        if cand not in used_voices:
            used_voices.add(cand)
            return cand
    fallback = (
        ["flux-kelsey-en", "flux-priya-en", "flux-elise-en", "flux-meena-en", "flux-sharon-en"]
        if gender in ("female", "child") or age == "child"
        else ["flux-cliff-en", "flux-conor-en", "flux-wade-en", "flux-naveen-en", "flux-tanner-en"]
    )
    for cand in fallback:
        if cand not in used_voices:
            used_voices.add(cand)
            return cand
    return pool[0]


def analyze_chunk_with_gemini(
    gemini_key: str,
    chunk_mp3: Path,
    chunk_idx: int,
    total_chunks: int,
    chunk_start: float,
    chunk_dur: float,
    known_speakers: list[dict[str, Any]],
    prior_summary: str,
) -> tuple[dict[str, Any], str]:
    client = _gemini_client(gemini_key, timeout_ms=45_000)
    uploaded = client.files.upload(file=str(chunk_mp3))
    try:
        for _ in range(20):
            state = getattr(getattr(uploaded, "state", None), "name", None) or str(getattr(uploaded, "state", ""))
            if state in ("ACTIVE", ""):
                break
            if state == "FAILED":
                raise RuntimeError("Gemini file upload FAILED")
            time.sleep(1.0)
            uploaded = client.files.get(name=uploaded.name)

        roster_txt = json.dumps(known_speakers, ensure_ascii=False) if known_speakers else "[]"
        prompt = (
            f"You are an expert anime ADR scene director listening to chunk #{chunk_idx} "
            f"({chunk_start:.1f}s to {chunk_start + chunk_dur:.1f}s, local chunk timestamps 0.0 to {chunk_dur:.2f}s) of an isolated vocal stem.\n"
            f"Known speaker roster so far (REUSE these exact speaker_ids when you hear the same voice, only add new IDs for genuinely new voices): {roster_txt}\n"
            f"Prior scene context: {prior_summary or 'Opening of episode/scene.'}\n\n"
            "Rules:\n"
            "- Listen directly to ACTUAL VOCAL TIMBRE, pitch, and delivery.\n"
            "- Straightforward tone guard: keep `english_dub_text` natural, direct, and faithful (avoid over-theatrical or invented insults like 'lapdog' when 'royal blood' / 'child of royalty' fits better). Keep `dub_direction` concise (<= 6 words).\n"
            f"- For EACH spoken line in this chunk (local timestamps 0.0 to {chunk_dur:.2f}s), provide `english_dub_text` AND a 25-35% shorter `compact_alt_text`.\n\n"
            "Return ONLY strict JSON:\n"
            "{\n"
            '  "scene_context": {"summary": "...", "genre_mood": "...", "relationships": "...", "proper_nouns": ["..."]},\n'
            '  "speakers": [{"speaker_id": "Speaker 0", "gender": "male|female|child|unknown", "age_group": "child|teen|young_adult|adult|elder", "is_narrator": true|false, "voice_description": "...", "suggested_tts_role": "narrator_male|narrator_female|adult_male|young_male|adult_female|young_female|child"}],\n'
            '  "segments": [{"start_sec": 0.5, "end_sec": 3.2, "speaker_id": "Speaker 0", "original_text": "...", "english_dub_text": "...", "compact_alt_text": "...", "emotion": "calm|excited|warm|serious", "dub_direction": "..."}]\n'
            "}"
        )
        for model_name in GEMINI_AUDIO_MODELS:
            if model_name in _EXHAUSTED_RPD_MODELS:
                continue
            for attempt in range(2):
                _pace_gemini_rpm(4.6)
                t0 = time.perf_counter()
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[uploaded, prompt],
                        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
                    )
                    raw_text = (getattr(resp, "text", None) or "").strip()
                    if raw_text.startswith("```"):
                        raw_text = re.sub(r"^```[a-zA-Z]*\s*", "", raw_text)
                        raw_text = re.sub(r"\s*```$", "", raw_text).strip()
                    raw_text = re.sub(r"\\u(?![0-9a-fA-F]{4})", r"\\\\u", raw_text)
                    parsed = json.loads(raw_text)
                    if isinstance(parsed, list):
                        parsed = parsed[0] if (parsed and isinstance(parsed[0], dict) and "segments" in parsed[0]) else {"scene_context": {}, "speakers": [], "segments": parsed}
                    if isinstance(parsed, dict):
                        el = round(time.perf_counter() - t0, 2)
                        print(f"[chunk {chunk_idx+1}/{total_chunks}] model={model_name} elapsed={el}s segs={len(parsed.get('segments') or [])}", flush=True)
                        return parsed, model_name
                except Exception as exc:
                    msg = repr(exc).lower()
                    el = round(time.perf_counter() - t0, 2)
                    print(f"[chunk {chunk_idx+1}/{total_chunks}] model={model_name} attempt={attempt+1} elapsed={el}s err={type(exc).__name__}", flush=True)
                    if "429" in msg or "resource_exhausted" in msg:
                        if "perday" in msg or "daily" in msg or "rpd" in msg or "quota" in msg and "minute" not in msg:
                            _EXHAUSTED_RPD_MODELS.add(model_name)
                            break
                        if attempt == 0:
                            time.sleep(15.0)
                            continue
                        break
                    if "503" in msg or "unavailable" in msg:
                        if attempt == 0:
                            time.sleep(8.0)
                            continue
                        break
                    break
        return {"scene_context": {}, "speakers": [], "segments": []}, "failed"
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def rewrite_shorter_line(gemini_key: str, original_ja: str, current_en: str, slot_sec: float, raw_dur: float) -> str:
    client = _gemini_client(gemini_key, timeout_ms=30_000)
    target_words = max(2, int(round(slot_sec * 2.5)))
    prompt = (
        f"Rewrite this English anime dubbing line naturally and directly so it speaks in {slot_sec:.2f}s "
        f"(currently {raw_dur:.2f}s, ~{target_words} words max). No theatrical insults. "
        "Output ONLY the rewritten English line.\n"
        f"Japanese: {original_ja}\nCurrent English: {current_en}"
    )
    for model_name in GEMINI_AUDIO_MODELS:
        if model_name in _EXHAUSTED_RPD_MODELS:
            continue
        _pace_gemini_rpm(4.6)
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            txt = (getattr(resp, "text", None) or "").strip().strip('"').strip("'")
            if txt:
                return txt
        except Exception:
            continue
    return current_en


async def synth_one_tts(deepgram_key: str, text: str, voice_id: str, page_num: int) -> bytes:
    for attempt in range(3):
        try:
            wav_bytes, _, _ = await asyncio.wait_for(
                deepgram_service.synthesize_deepgram_flux_detailed(
                    deepgram_key, text, voice_id=voice_id, speed=1.0, expressivity=0, page_number=page_num
                ),
                timeout=25.0,
            )
            return wav_bytes
        except Exception:
            if attempt == 2:
                raise
            await asyncio.sleep(2.0 if attempt == 0 else 5.0)
    raise RuntimeError("Unreachable")


def _premix_dub_batches(
    fitted_items: list[tuple[float, Path]],
    work_dir: Path,
    batch_size: int = 25,
) -> Path:
    """Mix large segment counts in batches of 25 so Windows CLI length limits are never hit."""
    batch_wavs: list[Path] = []
    for b_idx in range(0, len(fitted_items), batch_size):
        chunk = fitted_items[b_idx : b_idx + batch_size]
        b_out = work_dir / f"dub_batch_{b_idx // batch_size:02d}.wav"
        cmd = ["ffmpeg", "-y"]
        parts = []
        labels = []
        for i, (st_sec, fp) in enumerate(chunk):
            cmd.extend(["-i", str(fp)])
            parts.append(f"[{i}:a]adelay={max(0, int(round(st_sec * 1000)))}|{max(0, int(round(st_sec * 1000)))}[d{i}]")
            labels.append(f"[d{i}]")
        if len(labels) == 1:
            parts.append(f"{labels[0]}aresample=24000[out]")
        else:
            parts.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:normalize=0,aresample=24000[out]")
        cmd.extend(["-filter_complex", ";".join(parts), "-map", "[out]", "-ac", "1", "-ar", "24000", str(b_out)])
        subprocess.run(cmd, capture_output=True, check=True)
        batch_wavs.append(b_out)

    combined = work_dir / "dub_all_combined_24k.wav"
    cmd2 = ["ffmpeg", "-y"]
    for bw in batch_wavs:
        cmd2.extend(["-i", str(bw)])
    lbls2 = [f"[{i}:a]" for i in range(len(batch_wavs))]
    if len(lbls2) == 1:
        combined.write_bytes(batch_wavs[0].read_bytes())
    else:
        cmd2.extend(["-filter_complex", f"{''.join(lbls2)}amix=inputs={len(lbls2)}:duration=longest:normalize=0,aresample=24000[out]", "-map", "[out]", "-ac", "1", "-ar", "24000", str(combined)])
        subprocess.run(cmd2, capture_output=True, check=True)
    return combined


async def process_video(src_video: Path, out_dir: Path, gemini_key: str, deepgram_key: str) -> dict[str, Any]:
    stems_dir = out_dir / "stems"
    work_dir = out_dir / "work"
    segs_dir = work_dir / "segments"
    chunks_dir = work_dir / "chunks"
    stems_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    source_44k = work_dir / "source_44k.wav"
    vocals_wav = stems_dir / "vocals.wav"
    no_vocals_wav = stems_dir / "no_vocals.wav"
    final_mp4 = out_dir / "final_dubbed_45s.mp4"  # qa_dub_local auto-discovers final_dubbed.mp4 too; use final_dubbed.mp4
    final_mp4 = out_dir / "final_dubbed.mp4"

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    if not vocals_wav.is_file() or not no_vocals_wav.is_file():
        separation_service.extract_44k_stereo_audio(src_video, source_44k)
        separation_service.separate_vocals_and_bgm(source_44k, vocals_wav, no_vocals_wav)
    timings["stage0_separation_sec"] = round(time.perf_counter() - t0, 2)

    src_dur = video_service.probe_media_duration(src_video) or 360.0
    print(f"[{out_dir.name}] src={src_video.name} dur={src_dur:.2f}s sep={timings['stage0_separation_sec']}s", flush=True)

    # 60s Chunked Gemini Scene Director with disk checkpoints (chunks/chunk_XX.json)
    t1 = time.perf_counter()
    chunk_len = 60.0
    chunk_windows: list[tuple[int, float, float]] = []
    cur = 0.0
    cidx = 0
    while cur < src_dur - 0.5:
        cd = min(chunk_len, src_dur - cur)
        chunk_windows.append((cidx, cur, cd))
        cur += chunk_len
        cidx += 1
    total_chunks = len(chunk_windows)

    known_speakers: dict[str, dict[str, Any]] = {}
    all_raw_segments: list[dict[str, Any]] = []
    scene_summaries: list[str] = []
    chunk_models: dict[str, str] = {}
    ckpt_dir = out_dir / "chunks"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for chunk_idx, cursor, cdur in chunk_windows:
        ckpt_json = ckpt_dir / f"chunk_{chunk_idx:02d}.json"
        res: dict[str, Any] | None = None
        m_used = "cached"
        if ckpt_json.is_file():
            try:
                cached = json.loads(ckpt_json.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("segments"):
                    res = cached
                    m_used = str(cached.get("_model_used") or "cached")
                    print(f"[chunk {chunk_idx+1}/{total_chunks}] model={m_used} (cached) segs={len(cached.get('segments') or [])}", flush=True)
            except Exception:
                res = None
        if res is None:
            cmp3 = chunks_dir / f"chunk_{chunk_idx:02d}.mp3"
            if not cmp3.is_file():
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", f"{cursor:.3f}", "-t", f"{cdur:.3f}", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(cmp3)],
                    capture_output=True,
                    check=True,
                )
            res, m_used = analyze_chunk_with_gemini(
                gemini_key, cmp3, chunk_idx, total_chunks, cursor, cdur, list(known_speakers.values()), " ".join(scene_summaries[-2:])
            )
            if res.get("segments"):
                res["_model_used"] = m_used
                ckpt_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        chunk_models[f"chunk_{chunk_idx:02d}"] = m_used
        sc = res.get("scene_context") or {}
        if sc.get("summary"):
            scene_summaries.append(str(sc["summary"]))
        for spk in res.get("speakers") or []:
            sid = str(spk.get("speaker_id") or "").strip()
            if sid and sid not in known_speakers:
                known_speakers[sid] = spk
        for seg in res.get("segments") or []:
            st = cursor + max(0.0, float(seg.get("start_sec", 0.0)))
            en = cursor + min(cdur, max(float(seg.get("start_sec", 0.0)) + 0.25, float(seg.get("end_sec", 1.0))))
            if st >= src_dur - 0.15:
                continue
            all_raw_segments.append(
                {
                    "start_sec": round(st, 3),
                    "end_sec": round(min(src_dur, en), 3),
                    "speaker_id": str(seg.get("speaker_id") or "Speaker 0"),
                    "original_text": str(seg.get("original_text") or "").strip(),
                    "english_dub_text": str(seg.get("english_dub_text") or "").strip(),
                    "compact_alt_text": str(seg.get("compact_alt_text") or "").strip(),
                    "emotion": str(seg.get("emotion") or "neutral"),
                    "dub_direction": str(seg.get("dub_direction") or "").strip(),
                }
            )

    timings["pass1_gemini_director_sec"] = round(time.perf_counter() - t1, 2)

    # Distinct Voice Assignment
    used_voices: set[str] = set()
    speakers_list = list(known_speakers.values())
    speaker_voice_map: dict[str, str] = {}
    speaker_gender_map: dict[str, str] = {}
    for spk in speakers_list:
        sid = str(spk.get("speaker_id") or "Speaker 0")
        vid = auto_assign_distinct_voice(spk, used_voices)
        spk["voice_id"] = vid
        speaker_voice_map[sid] = vid
        speaker_gender_map[sid] = str(spk.get("gender") or "male").lower()

    all_raw_segments.sort(key=lambda s: s["start_sec"])
    segments: list[dict[str, Any]] = []
    for seg in all_raw_segments:
        txt_en = seg["english_dub_text"]
        if not txt_en:
            continue
        st = seg["start_sec"]
        en = max(st + 0.25, seg["end_sec"])
        sid = seg["speaker_id"]
        segments.append(
            {
                "index": len(segments),
                "start": round(st, 3),
                "end": round(en, 3),
                "slot_sec": round(en - st, 2),
                "speaker_id": sid,
                "voice_id": speaker_voice_map.get(sid, "flux-cliff-en"),
                "original_text": seg["original_text"],
                "english_dub_text": txt_en,
                "compact_alt_text": seg["compact_alt_text"],
                "emotion": seg["emotion"],
                "dub_direction": seg["dub_direction"],
            }
        )
    for i in range(len(segments) - 1):
        if segments[i]["end"] > segments[i + 1]["start"] - 0.02:
            segments[i]["end"] = round(max(segments[i]["start"] + 0.20, segments[i + 1]["start"] - 0.02), 3)
            segments[i]["slot_sec"] = round(segments[i]["end"] - segments[i]["start"], 2)

    # Ending Speaker Continuity Guard: prevent male closing cue from flipping to female without explicit female reaction
    if len(segments) >= 2:
        last = segments[-1]
        prev = segments[-2]
        last_g = speaker_gender_map.get(last["speaker_id"], "male")
        prev_g = speaker_gender_map.get(prev["speaker_id"], "male")
        low_txt = f"{last['english_dub_text']} {last['original_text']}".lower()
        is_explicit_reaction = any(tok in low_txt for tok in FEMALE_REACTION_TOKENS)
        if last_g in ("female", "child") and prev_g == "male" and (last["end"] - last["start"]) <= 2.0 and not is_explicit_reaction:
            print(f"[{out_dir.name}] [CONTINUITY_GUARD] tail seg {last['index']} ({last['start']:.2f}s) kept on {prev['speaker_id']} ({prev['voice_id']})", flush=True)
            last["speaker_id"] = prev["speaker_id"]
            last["voice_id"] = prev["voice_id"]

    (out_dir / "gemini_director_analysis.json").write_text(
        json.dumps({"scene_summaries": scene_summaries, "speakers": speakers_list, "segments": segments}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    orig_rms_dbs, clip_ref_db = dubbing_service.compute_segment_orig_rms_db(vocals_wav, segments)

    # Pass 2: TTS + Measure + Tighten Overflowing Lines
    t2 = time.perf_counter()
    seg_wav_paths: list[Path] = [segs_dir / f"seg_{i:04d}.wav" for i in range(len(segments))]
    sem = asyncio.Semaphore(2)
    timing_audit: list[dict[str, Any]] = [{} for _ in range(len(segments))]

    async def process_seg(idx: int) -> None:
        async with sem:
            t_seg = time.perf_counter()
            seg = segments[idx]
            slot_sec = float(seg["slot_sec"])
            wav_path = seg_wav_paths[idx]
            if wav_path.is_file() and wav_path.stat().st_size > 1024:
                wav_bytes = wav_path.read_bytes()
            else:
                wav_bytes = await synth_one_tts(deepgram_key, seg["english_dub_text"], seg["voice_id"], idx + 1)
            raw_dur = _trimmed_wav_dur(wav_bytes)
            rewritten = "no"
            final_text = seg["english_dub_text"]
            if raw_dur > slot_sec * 1.15:
                alt = seg["compact_alt_text"]
                if alt and len(alt) < len(final_text):
                    alt_bytes = await synth_one_tts(deepgram_key, alt, seg["voice_id"], idx + 1)
                    alt_dur = _trimmed_wav_dur(alt_bytes)
                    if alt_dur < raw_dur:
                        wav_bytes, raw_dur, final_text, rewritten = alt_bytes, alt_dur, alt, "compact_alt"
                if raw_dur > slot_sec * 1.15:
                    tight = await asyncio.to_thread(rewrite_shorter_line, gemini_key, seg["original_text"], final_text, slot_sec, raw_dur)
                    if tight and tight != final_text:
                        t_bytes = await synth_one_tts(deepgram_key, tight, seg["voice_id"], idx + 1)
                        t_dur = _trimmed_wav_dur(t_bytes)
                        if t_dur < raw_dur:
                            wav_bytes, raw_dur, final_text, rewritten = t_bytes, t_dur, tight, "gemini_rewrite"
            wav_path.write_bytes(wav_bytes)
            seg["final_text"] = final_text
            print(f"[tts {idx+1}/{len(segments)}] elapsed={round(time.perf_counter()-t_seg, 2)}s dur={raw_dur}s rewritten={rewritten}", flush=True)
            timing_audit[idx] = {
                "index": idx,
                "time": f"{seg['start']:.2f}-{seg['end']:.2f}s",
                "slot_sec": slot_sec,
                "raw_tts_dur": raw_dur,
                "rewritten": rewritten,
                "final_text": final_text,
            }

    await asyncio.gather(*(process_seg(i) for i in range(len(segments))))
    timings["pass2_tts_and_tighten_sec"] = round(time.perf_counter() - t2, 2)

    # Stage 4: Zero-Bleed Mux (pre-mix in batches if > 60 segments to avoid Windows CLI limit)
    t4 = time.perf_counter()
    seg_items = [
        {"wav_path": str(seg_wav_paths[i]), "start_sec": segments[i]["start"], "end_sec": segments[i]["end"], "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None}
        for i in range(len(segments))
    ]
    if len(seg_items) > 60:
        fitted_pairs: list[tuple[float, Path]] = []
        for idx, item in enumerate(seg_items):
            st_s = float(item["start_sec"])
            en_s = float(item["end_sec"])
            nxt_s = float(seg_items[idx + 1]["start_sec"]) if idx + 1 < len(seg_items) else en_s + 1.5
            max_slot = max(0.4, min(en_s - st_s + 0.35, max(en_s - st_s, nxt_s - st_s - 0.05)))
            fpath = work_dir / f"fitted_{idx:04d}.wav"
            _, applied_tempo, dub_after, gain_db, _ = dubbing_service.fit_segment_audio_to_slot(
                Path(item["wav_path"]), fpath, max_slot, orig_rms_db=item.get("orig_rms_db"), clip_ref_db=clip_ref_db
            )
            item["atempo"] = applied_tempo
            item["dub_rms_db_after"] = dub_after
            fitted_pairs.append((st_s, fpath))
        combined_dub = _premix_dub_batches(fitted_pairs, work_dir, batch_size=25)
        final_dur = dubbing_service.build_final_dubbed_video(
            src_video,
            [{"wav_path": str(combined_dub), "start_sec": 0.0, "end_sec": src_dur, "orig_rms_db": clip_ref_db}],
            final_mp4,
            work_dir,
            bg_volume=0.8,
            has_source_audio=True,
            clip_ref_db=clip_ref_db,
            no_vocals_wav=no_vocals_wav,
        )
    else:
        final_dur = dubbing_service.build_final_dubbed_video(
            src_video, seg_items, final_mp4, work_dir, bg_volume=0.8, has_source_audio=True, clip_ref_db=clip_ref_db, no_vocals_wav=no_vocals_wav
        )
    timings["stage4_mux_sec"] = round(time.perf_counter() - t4, 2)

    for i in range(len(segments)):
        fp = work_dir / f"fitted_{i:04d}.wav"
        f_dur = (video_service.probe_media_duration(fp) or 0.0) if fp.is_file() else timing_audit[i]["raw_tts_dur"]
        timing_audit[i]["final_dur"] = round(f_dur, 3)
        timing_audit[i]["tempo"] = round(min(1.15, max(0.90, float(seg_items[i].get("atempo", 1.0)))), 3)

    (out_dir / "timing_audit.json").write_text(json.dumps(timing_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    srt_lines = []
    for i, s in enumerate(segments, start=1):
        fd = timing_audit[i - 1]["final_dur"] or s["slot_sec"]
        srt_lines.extend([str(i), f"{_fmt_srt_ts(s['start'])} --> {_fmt_srt_ts(min(s['end'] + 0.25, s['start'] + fd))}", s["final_text"], ""])
    (out_dir / "english_dub.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    md_lines = [
        f"# Gemini Scene-Director 6m — `{out_dir.name}`",
        "",
        f"- Source: `{src_video.name}` (`{src_dur:.2f}s`) | Dubbed: `{final_dur:.3f}s` | Segments: `{len(segments)}` | Speakers: `{len(speakers_list)}`",
        "",
        "## Detected Speakers",
        "",
        "| Speaker | Gender | Age Group | Narrator | Role | Voice ID |",
        "|---|---|---|---|---|---|",
    ]
    for spk in speakers_list:
        md_lines.append(f"| {spk.get('speaker_id')} | {spk.get('gender')} | {spk.get('age_group')} | {spk.get('is_narrator')} | {spk.get('suggested_tts_role')} | {spk.get('voice_id')} |")
    md_lines.extend(["", "## Segments", "", "| # | Time | Speaker | Voice | Orig dB | Dub dB | Tempo | Source | Adapted EN |", "|---|---|---|---|---|---|---|---|---|"])
    for i, s in enumerate(segments):
        odb = orig_rms_dbs[i] if i < len(orig_rms_dbs) else 0.0
        ddb = seg_items[i].get("dub_rms_db_after", 0.0)
        t_v = timing_audit[i]["tempo"]
        md_lines.append(f"| {i} | {s['start']:.2f}-{s['end']:.2f}s | {s['speaker_id']} | {s['voice_id']} | {odb} | {ddb} | {t_v} | {s['original_text'].replace('|', '/')} | {s['final_text'].replace('|', '/')} |")
    (out_dir / "transcript_and_dub.md").write_text("\n".join(md_lines), encoding="utf-8")

    qa_res = qa_dub_local.run_qa(run_dir=out_dir, source_video=src_video, dubbed_video=final_mp4, no_vocals_wav=no_vocals_wav, vocals_wav=vocals_wav)
    (out_dir / "metrics.json").write_text(
        json.dumps({"timings_sec": timings, "total_sec": round(sum(timings.values()), 2), "peak_ram_mb": rss_mb(), "qa_overall": qa_res["overall"], "chunk_models": chunk_models}, indent=2),
        encoding="utf-8",
    )
    print(f"[{out_dir.name}] DONE dur={final_dur:.3f}s total={round(sum(timings.values()), 2)}s QA={qa_res['overall']}", flush=True)
    return qa_res


async def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "part1", "part2"], default="all")
    args = ap.parse_args()

    db = SessionLocal()
    try:
        integ = db.query(UserIntegration).filter(UserIntegration.gemini_key_encrypted.isnot(None), UserIntegration.deepgram_key_encrypted.isnot(None)).first()
        gemini_key = decrypt_secret(integ.gemini_key_encrypted)
        deepgram_key = decrypt_secret(integ.deepgram_key_encrypted)
    finally:
        db.close()

    jobs = [
        ("part1", REPO_ROOT / "real_clips" / "part_01.mp4", REPO_ROOT / "output" / "gemini_director_6m_part1"),
        ("part2", REPO_ROOT / "real_clips" / "part_02.mp4", REPO_ROOT / "output" / "gemini_director_6m_part2"),
    ]
    for tag, src, out in jobs:
        if args.only in ("all", tag):
            await process_video(src, out, gemini_key, deepgram_key)


if __name__ == "__main__":
    asyncio.run(main())
