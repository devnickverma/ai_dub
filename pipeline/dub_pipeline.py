"""AI Video Dubbing Studio — Core Dubbing Engine.

Importable and CLI-runnable 6-stage dubbing pipeline:
  1. Demucs vocal / BGM separation
  2. Deepgram nova-2 speaker diarization + peak-energy speaker profiles
  3. Burned-in subtitle OCR (RapidOCR) with Whisper turbo fallback + vocal-onset snapping
  4. Batched Gemini OCR typo polish or Glossary + rolling context translation
  5. IndexTTS-2.5 synthesis with silence trimming, native duration_factor & ffmpeg atempo
  6. Non-verbal vocal preservation, sidechain BGM ducking, MP4 mux & Google Drive export
"""

import argparse
import difflib
import glob
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Optional

if "/content/index-tts" not in sys.path:
    sys.path.append("/content/index-tts")

import cv2
import numpy as np
import torch
from deepgram import DeepgramClient
from google import genai
from google.genai import types
from pydantic import BaseModel
from pydub import AudioSegment
from rapidocr_onnxruntime import RapidOCR

TOTAL_STAGES = 6
DEFAULT_OUTPUT_DIR = "/content/output"
DEFAULT_WORK_BASE = "/content/work_temp"
DEFAULT_DRIVE_AI_DIR = "/content/drive/MyDrive/AI"
DEFAULT_VENV_BIN = "/content/index-tts/.venv/bin"

ProgressCallback = Callable[[dict[str, Any]], None]


def emit_progress(
    stage: int,
    label: str,
    current: int = 0,
    total: int = 0,
    percent: Optional[int] = None,
    detail: str = "",
    callback: Optional[ProgressCallback] = None,
    stage_timings: Optional[dict[str, float]] = None,
) -> None:
    """Emit a structured @@PROGRESS JSON event line for SSE streaming."""
    if percent is None:
        base = ((stage - 1) / TOTAL_STAGES) * 100.0
        span = 100.0 / TOTAL_STAGES
        frac = (current / total) if total > 0 else 0.0
        percent = int(min(100, max(0, round(base + span * frac))))

    payload: dict[str, Any] = {
        "stage": stage,
        "total_stages": TOTAL_STAGES,
        "label": label,
        "current": current,
        "total": total,
        "percent": percent,
        "detail": detail,
    }
    if stage_timings is not None:
        payload["stage_timings"] = dict(stage_timings)
    print(f"@@PROGRESS {json.dumps(payload, ensure_ascii=False)}", flush=True)
    if callback is not None:
        callback(payload)


def _fmt_dur(sec: float) -> str:
    if sec >= 60:
        m = int(sec // 60)
        s = int(round(sec % 60))
        return f"{m}m {s:02d}s"
    return f"{sec:.1f}s"


def _print_timing_summary(stage_timings: dict[str, float], total_s: float) -> None:
    names = {
        "1": "Demucs",
        "2": "Deepgram",
        "3": "Script",
        "4": "Polish",
        "5": "IndexTTS-2.5",
        "6": "Mix & Mux",
    }
    parts = [
        f"Stage {k} ({names[k]}): {_fmt_dur(stage_timings[k])}"
        for k in ("1", "2", "3", "4", "5", "6")
        if k in stage_timings
    ]
    parts.append(f"Total: {_fmt_dur(total_s)}")
    log("[TIMING] " + " | ".join(parts))


def log(msg: str) -> None:
    """Print a log line with immediate stdout flush for real-time SSE streaming."""
    print(msg, flush=True)


def assign_speaker(start_s: float, end_s: float, diarization_list: list[dict[str, Any]]) -> int:
    """Map any [start, end] window to the best-matching Deepgram speaker."""
    if not diarization_list:
        return 0
    overlaps: dict[int, float] = {}
    for u in diarization_list:
        ov = max(0.0, min(end_s, u["end"]) - max(start_s, u["start"]))
        if ov > 0:
            overlaps[u["speaker"]] = overlaps.get(u["speaker"], 0.0) + ov
    if overlaps:
        return max(overlaps, key=overlaps.get)
    mid = (start_s + end_s) / 2.0
    nearest = min(
        diarization_list,
        key=lambda u: abs(((u["start"] + u["end"]) / 2.0) - mid),
    )
    return nearest["speaker"]


def clean_ocr_text(result: Any) -> str:
    """Filter RapidOCR results by confidence and ASCII-letter ratio."""
    if not result:
        return ""
    lines = []
    for item in result:
        text, score = item[1].strip(), float(item[2])
        if score >= 0.65 and text:
            lines.append(text)
    joined = re.sub(r"\s+", " ", " ".join(lines)).strip()
    letters = sum(c.isalpha() and ord(c) < 128 for c in joined)
    if letters < 2 or (len(joined) > 0 and letters / max(len(joined.replace(" ", "")), 1) < 0.5):
        return ""
    return joined


def _is_same_sub(a: str, b: str) -> bool:
    al = re.sub(r"[^a-z0-9 ]", "", a.lower()).strip()
    bl = re.sub(r"[^a-z0-9 ]", "", b.lower()).strip()
    if not al or not bl:
        return False
    if al in bl or bl in al:
        return True
    return difflib.SequenceMatcher(None, al, bl).ratio() >= 0.65


def extract_burned_in_subtitles(
    video_path: str,
    max_sec: float = 0.0,
    sample_fps: float = 1.2,
    progress_cb: Optional[ProgressCallback] = None,
) -> Optional[list[dict[str, Any]]]:
    """Detect and fast-scan burned-in English subtitles from the bottom 25% strip."""
    ocr = RapidOCR()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    scan_limit = min(duration, max_sec) if max_sec > 0 else duration

    # Probe 12 frames across the scan window to check if burned-in English subs exist
    probe_times = np.linspace(1.0, max(2.0, scan_limit - 1.0), num=12)
    hits = 0
    for t in probe_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        crop = frame[int(h * 0.75) :, int(w * 0.05) : int(w * 0.95)]
        res, _ = ocr(crop)
        if clean_ocr_text(res):
            hits += 1

    if hits < 3:
        cap.release()
        return None

    log(f" -> Burned-in English subtitles detected ({hits}/12 probe frames). Fast-scanning at {sample_fps} fps...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_step = max(1, int(round(fps / sample_fps)))
    max_frame = int(scan_limit * fps)
    step = frame_step / fps

    raw_events: list[dict[str, Any]] = []
    prev_small = None
    last_txt = ""
    ocr_calls = 0
    dark_skips = 0
    frame_idx = 0

    while frame_idx < max_frame:
        ok = cap.grab()
        if not ok:
            break
        if frame_idx % frame_step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = frame_idx / fps
            h, w = frame.shape[:2]
            crop = frame[int(h * 0.75) :, int(w * 0.05) : int(w * 0.95)]

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, 32))

            # Skip empty/uniform dark frames before invoking RapidOCR
            if float(np.max(small)) < 35.0 or float(np.std(small)) < 8.0:
                txt = ""
                prev_small = small
                last_txt = ""
                dark_skips += 1
            elif prev_small is not None and float(np.mean(cv2.absdiff(small, prev_small))) < 3.2:
                txt = last_txt
            else:
                res, _ = ocr(crop)
                txt = clean_ocr_text(res)
                prev_small = small
                last_txt = txt
                ocr_calls += 1

            if txt:
                if raw_events and (t - raw_events[-1]["end"]) <= 1.2 and _is_same_sub(raw_events[-1]["text"], txt):
                    raw_events[-1]["end"] = t + step
                    if len(txt) > len(raw_events[-1]["text"]):
                        raw_events[-1]["text"] = txt
                else:
                    raw_events.append({"start": t, "end": t + step, "text": txt})

            if (frame_idx // frame_step) % 30 == 0:
                pct = min(100, int((frame_idx / max(max_frame, 1)) * 100))
                log(f"    OCR scanning... {pct}% ({ocr_calls} OCR calls, {dark_skips} dark skips)")
                emit_progress(
                    stage=3,
                    label="OCR / Script",
                    current=pct,
                    total=100,
                    detail=f"OCR scan {pct}% ({ocr_calls} calls)",
                    callback=progress_cb,
                )

        frame_idx += 1

    cap.release()
    log(f" -> Fast scan complete! {ocr_calls} OCR calls, {dark_skips} dark skips for {scan_limit:.0f}s video.")
    return [e for e in raw_events if (e["end"] - e["start"]) >= 0.4]


def snap_to_vocal_onset(
    vocals_seg: AudioSegment,
    start_s: float,
    end_s: float,
    search_pad_s: float = 0.6,
    frame_ms: int = 20,
) -> tuple[float, float]:
    """Snap [start_s, end_s] to actual speech onset/offset in vocals.wav using 20ms RMS energy."""
    total_dur_s = len(vocals_seg) / 1000.0
    win_start_s = max(0.0, start_s - search_pad_s)
    win_end_s = min(total_dur_s, end_s + search_pad_s)
    if win_end_s - win_start_s < 0.1:
        return start_s, end_s

    mono = vocals_seg[int(win_start_s * 1000) : int(win_end_s * 1000)].set_channels(1)
    max_amp = float(1 << (8 * mono.sample_width - 1))
    samples = np.array(mono.get_array_of_samples(), dtype=np.float32) / max_amp
    sr = mono.frame_rate
    frame_len = max(1, int(sr * (frame_ms / 1000.0)))
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return start_s, end_s

    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak_rms = float(np.max(rms))
    if peak_rms < 10 ** (-48.0 / 20.0):
        return start_s, end_s

    thresh = max(peak_rms * 0.12, 10 ** (-42.0 / 20.0))
    frame_times = win_start_s + (np.arange(n_frames) * (frame_ms / 1000.0))

    onset_mask = (frame_times >= start_s - search_pad_s) & (
        frame_times <= min(end_s, start_s + search_pad_s)
    )
    onset_hits = np.where(onset_mask & (rms >= thresh))[0]
    new_start = float(frame_times[onset_hits[0]]) if len(onset_hits) > 0 else start_s

    offset_mask = (frame_times >= max(new_start, end_s - search_pad_s)) & (
        frame_times <= end_s + search_pad_s
    )
    offset_hits = np.where(offset_mask & (rms >= thresh))[0]
    new_end = (
        float(frame_times[offset_hits[-1]] + (frame_ms / 1000.0))
        if len(offset_hits) > 0
        else end_s
    )

    if new_end - new_start < 0.25:
        return start_s, end_s
    return round(new_start, 3), round(new_end, 3)


def analyze_clip_acoustics(seg_audio: AudioSegment) -> tuple[float, float, float]:
    """Return (dBFS, RMS, spectral_centroid) for an AudioSegment."""
    mono = seg_audio.set_channels(1)
    samples = np.array(mono.get_array_of_samples(), dtype=np.float32)
    if len(samples) == 0:
        return -60.0, 0.0, 0.0
    rms = float(np.sqrt(np.mean(samples**2)))
    dbfs = float(mono.dBFS) if mono.dBFS != float("-inf") else -60.0
    spectrum = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / mono.frame_rate)
    spec_sum = float(np.sum(spectrum))
    centroid = float(np.sum(freqs * spectrum) / spec_sum) if spec_sum > 0 else 0.0
    return dbfs, rms, centroid


def trim_silence(
    seg: AudioSegment,
    silence_thresh_dbfs: float = -42.0,
    chunk_ms: int = 10,
    pad_ms: int = 15,
) -> AudioSegment:
    """Strip leading and trailing silence from a synthesized TTS clip."""
    if len(seg) <= chunk_ms * 2:
        return seg
    start_ms = 0
    while start_ms + chunk_ms < len(seg) and seg[start_ms : start_ms + chunk_ms].dBFS <= silence_thresh_dbfs:
        start_ms += chunk_ms
    end_ms = len(seg)
    while end_ms - chunk_ms > start_ms and seg[end_ms - chunk_ms : end_ms].dBFS <= silence_thresh_dbfs:
        end_ms -= chunk_ms
    start_ms = max(0, start_ms - pad_ms)
    end_ms = min(len(seg), end_ms + pad_ms)
    return seg[start_ms:end_ms] if end_ms > start_ms else seg


def time_fit_audio(in_wav: str, out_wav: str, max_dur_sec: float) -> float:
    """Trim silence and apply ffmpeg atempo (up to 1.28x) if clip exceeds max_dur_sec."""
    seg = trim_silence(AudioSegment.from_wav(in_wav))
    actual_dur = len(seg) / 1000.0
    if actual_dur <= max_dur_sec or max_dur_sec <= 0.25:
        seg.export(out_wav, format="wav")
        return actual_dur
    trimmed_tmp = out_wav + ".trimmed.wav"
    seg.export(trimmed_tmp, format="wav")
    tempo = min(actual_dur / max_dur_sec, 1.28)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            trimmed_tmp,
            "-filter:a",
            f"atempo={tempo:.3f}",
            out_wav,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    if os.path.exists(trimmed_tmp):
        os.remove(trimmed_tmp)
    return actual_dur / tempo


def _build_speaker_refs(
    work_dir: str,
    full_vocals: AudioSegment,
    dg_utterances: list[dict[str, Any]],
    utterances_data: list[dict[str, Any]],
) -> dict[int, str]:
    """Build peak-energy clean speaker voice profiles from Deepgram diarization."""
    speaker_candidates: dict[int, list[tuple[float, AudioSegment]]] = {}
    for idx, utt in enumerate(dg_utterances):
        dur = utt["end"] - utt["start"]
        if dur < 1.4 or dur > 10.0:
            continue
        prev_end = dg_utterances[idx - 1]["end"] if idx > 0 else 0.0
        next_start = dg_utterances[idx + 1]["start"] if idx + 1 < len(dg_utterances) else 999999.0
        if utt["start"] < prev_end - 0.05 or utt["end"] > next_start + 0.05:
            continue
        clip = full_vocals[int(utt["start"] * 1000) : int(utt["end"] * 1000)]
        _, rms, _ = analyze_clip_acoustics(clip)
        speaker_candidates.setdefault(utt["speaker"], []).append((rms, clip))

    speaker_refs: dict[int, str] = {}
    for spk, items in speaker_candidates.items():
        ref_file = os.path.join(work_dir, f"ref_speaker_{spk}.wav")
        if os.path.exists(ref_file):
            speaker_refs[spk] = ref_file
            continue
        items.sort(key=lambda x: x[0], reverse=True)
        combined = AudioSegment.empty()
        for _, clip in items:
            if len(combined) >= 11000:
                break
            combined += clip + AudioSegment.silent(duration=120)
        combined.export(ref_file, format="wav")
        speaker_refs[spk] = ref_file
        log(f" -> Speaker {spk}: {len(combined)/1000:.1f}s peak-energy voice profile saved.")

    for utt in dg_utterances + utterances_data:
        spk = utt["speaker"]
        if spk not in speaker_refs:
            ref_file = os.path.join(work_dir, f"ref_speaker_{spk}.wav")
            if not os.path.exists(ref_file):
                clip = full_vocals[int(utt["start"] * 1000) : int(utt["end"] * 1000)]
                if len(clip) < 300:
                    clip = clip + AudioSegment.silent(duration=300 - len(clip))
                clip.export(ref_file, format="wav")
            speaker_refs[spk] = ref_file

    return speaker_refs


def _compute_acoustics(
    full_vocals: AudioSegment,
    utterances_data: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Compute per-line acoustic metrics and tone tags relative to speaker baseline."""
    speaker_dbfs_list: dict[int, list[float]] = {}
    speaker_centroid_list: dict[int, list[float]] = {}
    line_acoustics: dict[int, dict[str, Any]] = {}

    for idx, utt in enumerate(utterances_data):
        clip = full_vocals[int(utt["start"] * 1000) : int(utt["end"] * 1000)]
        dbfs, rms, centroid = analyze_clip_acoustics(clip)
        line_acoustics[idx] = {"dbfs": dbfs, "rms": rms, "centroid": centroid}
        if dbfs > -48.0:
            speaker_dbfs_list.setdefault(utt["speaker"], []).append(dbfs)
            speaker_centroid_list.setdefault(utt["speaker"], []).append(centroid)

    speaker_baseline: dict[int, dict[str, float]] = {}
    for spk in speaker_dbfs_list:
        speaker_baseline[spk] = {
            "median_dbfs": float(np.median(speaker_dbfs_list[spk])),
            "median_centroid": float(np.median(speaker_centroid_list[spk])),
        }

    for idx, utt in enumerate(utterances_data):
        spk = utt["speaker"]
        base = speaker_baseline.get(spk, {"median_dbfs": -24.0, "median_centroid": 1200.0})
        rel_db = line_acoustics[idx]["dbfs"] - base["median_dbfs"]
        rel_bright = (line_acoustics[idx]["centroid"] - base["median_centroid"]) / max(
            base["median_centroid"], 1.0
        )
        norm_intensity = float(np.clip(0.5 + (rel_db / 12.0) + (rel_bright * 0.25), 0.0, 1.0))
        if rel_db >= 4.0 or norm_intensity >= 0.80:
            tone_tag = "loud/shouting/high-energy"
        elif rel_db >= 1.5 or norm_intensity >= 0.65:
            tone_tag = "firm/energetic"
        elif rel_db <= -4.0 or norm_intensity <= 0.30:
            tone_tag = "quiet/soft/whisper"
        else:
            tone_tag = "normal/conversational"
        line_acoustics[idx].update(
            {"rel_db": round(rel_db, 2), "norm_intensity": round(norm_intensity, 3), "tone_tag": tone_tag}
        )

    return line_acoustics


def _line_cache_hash(text: str, speaker: int, emo_alpha: float) -> str:
    raw = f"{speaker}|{emo_alpha:.2f}|{text}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def run_pipeline(
    input_video: str = "",
    test_seconds: float = 0.0,
    extract_only: bool = False,
    resume_from_script: str = "",
    script_source: str = "auto",
    output_dir: str = DEFAULT_OUTPUT_DIR,
    work_base: str = DEFAULT_WORK_BASE,
    drive_ai_dir: str = DEFAULT_DRIVE_AI_DIR,
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    """Execute the full or partial AI dubbing pipeline and return result metadata."""
    if script_source not in ("auto", "ocr", "audio"):
        raise ValueError(f"Invalid script_source '{script_source}'; expected 'auto', 'ocr', or 'audio'.")
    # Locate input video
    if resume_from_script:
        if not os.path.exists(resume_from_script):
            raise FileNotFoundError(f"Script JSON not found: {resume_from_script}")
        with open(resume_from_script, "r", encoding="utf-8") as f:
            script_payload = json.load(f)
        if not input_video:
            input_video = script_payload.get("video_path", "")
        if test_seconds <= 0:
            test_seconds = float(script_payload.get("test_seconds", 0.0))

    if input_video and os.path.exists(input_video):
        resolved_video = input_video
    else:
        input_files = glob.glob("/content/input/*.*")
        if not input_files:
            raise FileNotFoundError(
                "No input video found. Pass --input-video or upload a video to /content/input/."
            )
        resolved_video = input_files[0]

    t_pipeline_start = time.time()
    stage_timings: dict[str, float] = {}

    if torch.cuda.is_available():
        log(f"Device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        log("⚠️ WARNING: CUDA not available — running on CPU!")

    video_stem = os.path.splitext(os.path.basename(resolved_video))[0]
    log(f"Input video: {resolved_video} (stem: {video_stem})")

    work_dir = os.path.join(work_base, video_stem)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)

    output_video = os.path.join(
        output_dir,
        f"{video_stem}_preview_{int(test_seconds)}s.mp4"
        if test_seconds > 0
        else f"{video_stem}_dub.mp4",
    )
    editable_script_path = os.path.join(work_dir, "editable_script.json")

    is_preview = test_seconds > 0
    stem_subdir = f"separated_preview_{int(test_seconds)}s" if is_preview else "separated"
    raw_audio_name = f"raw_audio_preview_{int(test_seconds)}s.wav" if is_preview else "raw_audio.wav"
    raw_stem = os.path.splitext(raw_audio_name)[0]
    vocals_path = os.path.join(work_dir, stem_subdir, "htdemucs", raw_stem, "vocals.wav")
    bg_music_path = os.path.join(work_dir, stem_subdir, "htdemucs", raw_stem, "no_vocals.wav")
    if resume_from_script and not os.path.exists(vocals_path):
        vocals_path = os.path.join(work_dir, "separated/htdemucs/raw_audio/vocals.wav")
        bg_music_path = os.path.join(work_dir, "separated/htdemucs/raw_audio/no_vocals.wav")

    stage3_label = (
        "Speech (Whisper)" if script_source == "audio"
        else ("OCR (Subtitles)" if script_source == "ocr" else "OCR / Script")
    )

    if not resume_from_script:
        # ------------------------------------------------------------------
        # Stage 1/6: Demucs Vocal & BGM Separation
        # ------------------------------------------------------------------
        t_s1 = time.time()
        emit_progress(1, "Demucs", 0, 1, detail="Checking separated stems...", callback=progress_cb, stage_timings=stage_timings)
        if not os.path.exists(vocals_path):
            log("1/6: Separating vocals from background music & SFX (Demucs)...")
            raw_audio = os.path.join(work_dir, raw_audio_name)
            ff_cmd = ["ffmpeg", "-y", "-i", resolved_video]
            if is_preview:
                ff_cmd.extend(["-t", str(test_seconds + 2)])
            ff_cmd.extend(["-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", raw_audio])
            subprocess.run(ff_cmd, check=True)
            demucs_bin = os.path.join(DEFAULT_VENV_BIN, "demucs")
            if not os.path.exists(demucs_bin):
                demucs_bin = "demucs"
            demucs_cmd = [demucs_bin, "--two-stems=vocals"]
            if torch.cuda.is_available():
                demucs_cmd.extend(["-d", "cuda"])
            demucs_cmd.extend(["-o", os.path.join(work_dir, stem_subdir), raw_audio])
            subprocess.run(demucs_cmd, check=True)
        else:
            log("1/6: Using cached separated vocals...")
        stage_timings["1"] = round(time.time() - t_s1, 1)
        emit_progress(1, "Demucs", 1, 1, detail=f"Vocals & BGM ready ({stage_timings['1']}s)", callback=progress_cb, stage_timings=stage_timings)

        # ------------------------------------------------------------------
        # Stage 2/6: Deepgram Speaker Diarization
        # ------------------------------------------------------------------
        t_s2 = time.time()
        emit_progress(2, "Diarization", 0, 1, detail="Running speaker diarization...", callback=progress_cb, stage_timings=stage_timings)
        cache_utts_path = os.path.join(
            work_dir,
            f"utterances_cache_{int(test_seconds)}s.json" if is_preview else "utterances_cache.json",
        )
        if not os.path.exists(cache_utts_path):
            log("2/6: Identifying speakers with Deepgram...")
            dg_client = DeepgramClient(api_key=os.environ.get("DEEPGRAM_API_KEY"))
            with open(vocals_path, "rb") as audio_file:
                response = dg_client.listen.v1.media.transcribe_file(
                    request=audio_file.read(),
                    model="nova-2",
                    smart_format=True,
                    diarize=True,
                    utterances=True,
                    detect_language=True,
                )
            dg_utterances = [
                {
                    "speaker": u.speaker,
                    "start": u.start,
                    "end": u.end,
                    "transcript": u.transcript,
                }
                for u in response.results.utterances
            ]
            with open(cache_utts_path, "w", encoding="utf-8") as f:
                json.dump(dg_utterances, f)
        else:
            log("2/6: Using cached Deepgram speaker segments...")
            with open(cache_utts_path, "r", encoding="utf-8") as f:
                dg_utterances = json.load(f)
        stage_timings["2"] = round(time.time() - t_s2, 1)
        emit_progress(2, "Diarization", 1, 1, detail=f"{len(dg_utterances)} speaker turns ({stage_timings['2']}s)", callback=progress_cb, stage_timings=stage_timings)

        # ------------------------------------------------------------------
        # Stage 3/6: Auto-Detect Burned-In Subtitles (OCR) vs. Whisper Audio
        # ------------------------------------------------------------------
        t_s3 = time.time()
        emit_progress(3, stage3_label, 0, 100, detail="Resolving script source...", callback=progress_cb, stage_timings=stage_timings)
        log(f"3/6: Resolving script source (mode={script_source})...")
        ocr_cache_path = os.path.join(
            work_dir,
            f"ocr_subs_{int(test_seconds)}s.json" if test_seconds > 0 else "ocr_subs_full.json",
        )
        used_ocr_subs = False
        utterances_data: list[dict[str, Any]] = []

        if script_source in ("auto", "ocr"):
            if os.path.exists(ocr_cache_path):
                with open(ocr_cache_path, "r", encoding="utf-8") as f:
                    cached_ocr = json.load(f)
                if cached_ocr:
                    used_ocr_subs = True
                    utterances_data = cached_ocr
                    log(f" -> Loaded {len(utterances_data)} cached burned-in subtitle lines.")
            else:
                ocr_events = extract_burned_in_subtitles(
                    resolved_video,
                    max_sec=test_seconds,
                    sample_fps=1.2,
                    progress_cb=progress_cb,
                )
                if ocr_events:
                    used_ocr_subs = True
                    utterances_data = [
                        {
                            "speaker": assign_speaker(e["start"], e["end"], dg_utterances),
                            "start": round(e["start"], 2),
                            "end": round(e["end"], 2),
                            "transcript": e["text"],
                            "english_text": e["text"],
                        }
                        for e in ocr_events
                    ]
                    with open(ocr_cache_path, "w", encoding="utf-8") as f:
                        json.dump(utterances_data, f, indent=2, ensure_ascii=False)
                    log(f" -> Extracted {len(utterances_data)} burned-in English subtitle lines.")

            if script_source == "ocr" and not used_ocr_subs:
                raise RuntimeError("No burned-in English subtitles detected while --script-source ocr was selected.")
        else:
            log(" -> Skipping burned-in subtitle OCR (--script-source audio selected).")

        if not used_ocr_subs:
            log(" -> Using Whisper (turbo) audio transcription...")
            whisper_cache_path = os.path.join(
                work_dir,
                f"whisper_utts_cache_{int(test_seconds)}s.json" if is_preview else "whisper_utts_cache.json",
            )
            if os.path.exists(whisper_cache_path):
                with open(whisper_cache_path, "r", encoding="utf-8") as f:
                    utterances_data = json.load(f)
                log(f" -> Loaded {len(utterances_data)} cached Whisper utterances.")
            else:
                import whisper

                log(" -> Loading Whisper (turbo) model...")
                emit_progress(3, stage3_label, 15, 100, detail="Loading Whisper turbo model...", callback=progress_cb, stage_timings=stage_timings)
                t_wh = time.time()
                w_model = whisper.load_model("turbo")
                log(" -> Transcribing audio with Whisper (turbo)...")
                emit_progress(3, stage3_label, 40, 100, detail="Transcribing audio (Whisper turbo)...", callback=progress_cb, stage_timings=stage_timings)
                w_res = w_model.transcribe(
                    vocals_path,
                    fp16=torch.cuda.is_available(),
                    verbose=False,
                    condition_on_previous_text=False,
                )
                utterances_data = [
                    {
                        "speaker": assign_speaker(seg["start"], seg["end"], dg_utterances),
                        "start": round(seg["start"], 2),
                        "end": round(seg["end"], 2),
                        "transcript": seg["text"].strip(),
                    }
                    for seg in w_res["segments"]
                    if seg["text"].strip()
                ]
                del w_model
                torch.cuda.empty_cache()
                with open(whisper_cache_path, "w", encoding="utf-8") as f:
                    json.dump(utterances_data, f, indent=2, ensure_ascii=False)
                log(f" -> Whisper transcription finished in {time.time() - t_wh:.1f}s ({len(utterances_data)} segments).")

        full_vocals = AudioSegment.from_wav(vocals_path)
        if used_ocr_subs:
            log(" -> Snapping burned-in subtitle timestamps to vocal onsets in vocals.wav...")
            for utt in utterances_data:
                snapped_s, snapped_e = snap_to_vocal_onset(full_vocals, utt["start"], utt["end"])
                utt["start"] = snapped_s
                utt["end"] = snapped_e

        line_acoustics = _compute_acoustics(full_vocals, utterances_data)
        speaker_refs = _build_speaker_refs(work_dir, full_vocals, dg_utterances, utterances_data)
        stage_timings["3"] = round(time.time() - t_s3, 1)
        emit_progress(3, stage3_label, 100, 100, detail=f"{len(utterances_data)} lines extracted ({stage_timings['3']}s)", callback=progress_cb, stage_timings=stage_timings)

        # ------------------------------------------------------------------
        # Stage 4/6: Script Preparation (Gemini Polish / Translation)
        # ------------------------------------------------------------------
        t_s4 = time.time()
        target_utts = [
            (idx, u)
            for idx, u in enumerate(utterances_data)
            if test_seconds <= 0 or u["start"] < test_seconds
        ]

        gemini_client = genai.Client(
            api_key=os.environ.get("GEMINI_API_KEY"),
            http_options=types.HttpOptions(timeout=30000),
        )

        if used_ocr_subs:
            log("4/6: Polishing burned-in English subtitles in batches of 50 (fixing OCR typos only)...")

            class PolishedLine(BaseModel):
                line_index: int
                english_text: str

            class PolishResult(BaseModel):
                lines: list[PolishedLine]

            directed_map = {idx: {"english_text": u["english_text"]} for idx, u in target_utts}
            ocr_batch_size = 50
            total_batches = max(1, (len(target_utts) + ocr_batch_size - 1) // ocr_batch_size)
            for b_i, b_start in enumerate(range(0, len(target_utts), ocr_batch_size)):
                batch = target_utts[b_start : b_start + ocr_batch_size]
                emit_progress(
                    4, "Polish", b_i, total_batches,
                    detail=f"Polishing OCR batch {b_i + 1}/{total_batches}",
                    callback=progress_cb,
                )
                ocr_payload = "\n".join([f"Index {idx} | {u['english_text']}" for idx, u in batch])
                polish_prompt = (
                    "Fix ONLY obvious OCR typos, stray single letters, or broken spacing/punctuation "
                    "(e.g., 'power,e' -> 'power,', 'w we' -> 'we', 'Eversince we f first' -> 'Ever since we first'). "
                    "Do NOT rephrase, translate, or change character names.\n\n"
                    f"{ocr_payload}"
                )
                for model_name in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"]:
                    try:
                        resp = gemini_client.models.generate_content(
                            model=model_name,
                            contents=polish_prompt,
                            config={
                                "response_mime_type": "application/json",
                                "response_schema": PolishResult,
                            },
                        )
                        for item in json.loads(resp.text)["lines"]:
                            directed_map[item["line_index"]] = {"english_text": item["english_text"]}
                        log(f"    [OK] Polished OCR batch {b_i + 1} ({len(batch)} lines) with {model_name}")
                        break
                    except Exception as e:
                        log(f"    [!] OCR polish skipped on {model_name} ({type(e).__name__}), trying next...")
        else:
            log("4/6: Building consistent glossary & adapting script with Gemini...")

            class GlossaryTerm(BaseModel):
                original: str
                english: str

            class GlossaryResult(BaseModel):
                terms: list[GlossaryTerm]

            class DirectedLine(BaseModel):
                line_index: int
                english_text: str

            class BatchResult(BaseModel):
                lines: list[DirectedLine]

            models_fallback = [
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3.6-flash",
                "gemini-3.8-flash",
            ]

            def generate_with_fallback(prompt: str, schema: Any) -> Any:
                for _ in range(3):
                    for model_name in models_fallback:
                        try:
                            t0 = time.time()
                            resp = gemini_client.models.generate_content(
                                model=model_name,
                                contents=prompt,
                                config={
                                    "response_mime_type": "application/json",
                                    "response_schema": schema,
                                },
                            )
                            log(f"    [OK] {model_name} responded in {time.time() - t0:.1f}s")
                            return resp
                        except Exception as e:
                            log(f"    [!] {model_name} skipped ({type(e).__name__}: {e}), switching...")
                            time.sleep(1)
                    time.sleep(4)
                raise RuntimeError("All Gemini models temporarily busy. Re-run to resume from cache.")

            glossary_cache_path = os.path.join(work_dir, "glossary_cache.json")
            if os.path.exists(glossary_cache_path):
                with open(glossary_cache_path, "r", encoding="utf-8") as f:
                    glossary_terms = json.load(f)
            else:
                full_preview = "\n".join(
                    [f"Spk {u['speaker']}: {u['transcript']}" for u in utterances_data[:120]]
                )
                g_resp = generate_with_fallback(
                    "Extract up to 20 important proper nouns, character names, places, or recurring terms "
                    f"and provide one consistent English spelling for each.\n\n{full_preview}",
                    GlossaryResult,
                )
                glossary_terms = json.loads(g_resp.text).get("terms", [])
                with open(glossary_cache_path, "w", encoding="utf-8") as f:
                    json.dump(glossary_terms, f, ensure_ascii=False)

            glossary_str = (
                "\n".join([f"- {t['original']} -> {t['english']}" for t in glossary_terms])
                if glossary_terms
                else "(None)"
            )

            directed_cache_path = os.path.join(work_dir, "directed_whisper_cache.json")
            if os.path.exists(directed_cache_path):
                with open(directed_cache_path, "r", encoding="utf-8") as f:
                    directed_map = {int(k): v for k, v in json.load(f).items()}
            else:
                directed_map = {}

            batch_size = 18
            total_batches = max(1, (len(target_utts) + batch_size - 1) // batch_size)
            for b_i, b_start in enumerate(range(0, len(target_utts), batch_size)):
                batch = target_utts[b_start : b_start + batch_size]
                if all(idx in directed_map for idx, _ in batch):
                    continue
                emit_progress(
                    4, "Polish", b_i, total_batches,
                    detail=f"Adapting batch {b_i + 1}/{total_batches}",
                    callback=progress_cb,
                )
                prev_context = [
                    f"Spk {utterances_data[p]['speaker']}: {directed_map[p]['english_text']}"
                    for p in range(max(0, batch[0][0] - 2), batch[0][0])
                    if p in directed_map
                ]
                context_block = "\n".join(prev_context) if prev_context else "(Start of video)"
                lines_payload = "\n".join(
                    [
                        f"Index {idx} | Spk {u['speaker']} | Window {u['end'] - u['start']:.2f}s "
                        f"(~{max(2, int((u['end'] - u['start']) * 4.2))} syllables) | "
                        f"[Tone: {line_acoustics[idx]['tone_tag']}] | {u['transcript']}"
                        for idx, u in batch
                    ]
                )
                director_prompt = (
                    "You are an expert dubbing script adapter for videos, films, podcasts, and shows.\n"
                    f"Glossary:\n{glossary_str}\n\n"
                    f"Previous lines:\n{context_block}\n\n"
                    "For each line:\n"
                    "1. Adapt into natural spoken English matching the target syllable budget.\n"
                    "2. Match phrasing/punctuation to the [Tone: ...] tag.\n"
                    "3. Keep names 100% consistent with the glossary.\n\n"
                    f"{lines_payload}"
                )
                resp = generate_with_fallback(director_prompt, BatchResult)
                for item in json.loads(resp.text)["lines"]:
                    directed_map[item["line_index"]] = item
                with open(directed_cache_path, "w", encoding="utf-8") as f:
                    json.dump(directed_map, f, ensure_ascii=False)
                time.sleep(1.0)

        # Save unified editable script JSON for review/editing
        editable_lines = []
        for idx, u in target_utts:
            ac = line_acoustics[idx]
            editable_lines.append(
                {
                    "line_index": idx,
                    "speaker": int(u["speaker"]),
                    "start": float(u["start"]),
                    "end": float(u["end"]),
                    "transcript": u.get("transcript", ""),
                    "english_text": directed_map.get(idx, {}).get("english_text", u.get("english_text", u.get("transcript", ""))),
                    "tone_tag": ac["tone_tag"],
                    "rel_db": ac["rel_db"],
                    "norm_intensity": ac["norm_intensity"],
                }
            )
        script_doc = {
            "video_path": resolved_video,
            "video_stem": video_stem,
            "test_seconds": test_seconds,
            "used_ocr_subs": used_ocr_subs,
            "lines": editable_lines,
        }
        with open(editable_script_path, "w", encoding="utf-8") as f:
            json.dump(script_doc, f, indent=2, ensure_ascii=False)
        log(f" -> Saved editable script ({len(editable_lines)} lines) to {editable_script_path}")
        stage_timings["4"] = round(time.time() - t_s4, 1)
        emit_progress(4, "Polish", 1, 1, detail=f"{len(editable_lines)} lines ready ({stage_timings['4']}s)", callback=progress_cb, stage_timings=stage_timings)

        if extract_only:
            emit_progress(
                4,
                "Polish",
                len(editable_lines),
                len(editable_lines),
                percent=100,
                detail="Script extraction complete (ready for review)",
                callback=progress_cb,
                stage_timings=stage_timings,
            )
            _print_timing_summary(stage_timings, time.time() - t_pipeline_start)
            log(f"\nScript extraction complete! Edit at: {editable_script_path}")
            return {
                "status": "extracted",
                "video_stem": video_stem,
                "script_path": editable_script_path,
                "line_count": len(editable_lines),
                "stage_timings": stage_timings,
            }
    else:
        # Resume from user-edited script JSON (Stages 5-6)
        log(f"Resuming from edited script: {resume_from_script}")
        if not os.path.exists(vocals_path) or not os.path.exists(bg_music_path):
            raise FileNotFoundError(
                f"Cached stems missing in {work_dir}. Run extraction or full pipeline first."
            )
        full_vocals = AudioSegment.from_wav(vocals_path)
        cache_utts_path = os.path.join(work_dir, "utterances_cache.json")
        dg_utterances = []
        if os.path.exists(cache_utts_path):
            with open(cache_utts_path, "r", encoding="utf-8") as f:
                dg_utterances = json.load(f)

        raw_lines = script_payload.get("lines", [])
        utterances_data = []
        directed_map = {}
        line_acoustics = {}
        for pos, item in enumerate(raw_lines):
            idx = int(item.get("line_index", pos))
            utterances_data.append(
                {
                    "speaker": int(item["speaker"]),
                    "start": float(item["start"]),
                    "end": float(item["end"]),
                    "transcript": item.get("transcript", ""),
                }
            )
            directed_map[idx] = {"english_text": item["english_text"]}
            line_acoustics[idx] = {
                "tone_tag": item.get("tone_tag", "normal/conversational"),
                "rel_db": float(item.get("rel_db", 0.0)),
                "norm_intensity": float(item.get("norm_intensity", 0.5)),
            }
        target_utts = [(int(item.get("line_index", pos)), utterances_data[pos]) for pos, item in enumerate(raw_lines)]
        speaker_refs = _build_speaker_refs(work_dir, full_vocals, dg_utterances, utterances_data)
        emit_progress(4, "Polish", 1, 1, detail=f"Loaded {len(target_utts)} edited lines", callback=progress_cb)

    # ------------------------------------------------------------------
    # Stage 5/6: IndexTTS-2.5 Synthesis with Silence Trimming & Duration Fit
    # ------------------------------------------------------------------
    t_s5 = time.time()
    log("5/6: Synthesizing English dialogue with IndexTTS-2.5...")
    emit_progress(5, "IndexTTS-2.5", 0, max(1, len(target_utts)), detail="Loading IndexTTS-2.5...", callback=progress_cb, stage_timings=stage_timings)

    # Self-healing guard: remove any partial/empty HF cache directories before IndexTTS2 loads
    hf_cache_dir = "/content/index-tts/checkpoints/hf_cache"
    if os.path.isdir(hf_cache_dir):
        for entry in os.listdir(hf_cache_dir):
            sub = os.path.join(hf_cache_dir, entry)
            if not os.path.isdir(sub):
                continue
            has_weights = any(
                fn.endswith((".safetensors", ".bin", ".pth", ".pt"))
                for _, _, files in os.walk(sub)
                for fn in files
            )
            if not has_weights:
                log(f"⚠️ WARNING: Removing partial/corrupted HF cache directory: {sub}")
                shutil.rmtree(sub, ignore_errors=True)

    from indextts.infer_v2_5 import IndexTTS2

    init_params = inspect.signature(IndexTTS2.__init__).parameters
    tts_kwargs: dict[str, Any] = {
        "cfg_path": "/content/index-tts/checkpoints/config.yaml",
        "model_dir": "/content/index-tts/checkpoints",
    }
    if "use_fp16" in init_params:
        tts_kwargs["use_fp16"] = torch.cuda.is_available()
    if "use_bf16" in init_params:
        tts_kwargs["use_bf16"] = torch.cuda.is_bf16_supported()

    tts = IndexTTS2(**tts_kwargs)
    supports_duration_factor = "duration_factor" in inspect.signature(tts.infer).parameters

    total_ms = int(test_seconds * 1000) if test_seconds > 0 else len(full_vocals)
    final_dub_track = AudioSegment.silent(duration=total_ms)
    dubbed_windows: list[tuple[int, int]] = []
    total_lines = len(target_utts)

    for count, (idx, utt) in enumerate(target_utts):
        if idx not in directed_map:
            continue
        line_data = directed_map[idx]
        ac = line_acoustics[idx]
        spk = utt["speaker"]
        start_ms = int(utt["start"] * 1000)
        end_ms = int(utt["end"] * 1000)
        orig_dur_sec = (end_ms - start_ms) / 1000.0
        next_start_ms = (
            int(target_utts[count + 1][1]["start"] * 1000)
            if count + 1 < total_lines
            else total_ms
        )
        available_dur = max(0.4, (min(next_start_ms - 60, end_ms + 350) - start_ms) / 1000.0)

        orig_emo_path = os.path.join(work_dir, f"orig_hybrid_emo_{idx}.wav")
        if not os.path.exists(orig_emo_path):
            orig_slice = full_vocals[start_ms:end_ms]
            if len(orig_slice) < 300:
                orig_slice = orig_slice + AudioSegment.silent(duration=300 - len(orig_slice))
            orig_slice.export(orig_emo_path, format="wav")

        if orig_dur_sec < 0.85:
            emo_alpha = 0.50 if ac["norm_intensity"] >= 0.70 else 0.35
        else:
            emo_alpha = round(0.55 + (ac["norm_intensity"] * 0.37), 2)

        raw_dub_path = os.path.join(work_dir, f"dub_hybrid_raw_{idx}.wav")
        raw_meta_path = os.path.join(work_dir, f"dub_hybrid_raw_{idx}.meta.json")
        fitted_dub_path = os.path.join(work_dir, f"dub_hybrid_fit_{idx}.wav")

        line_text = line_data["english_text"]
        line_hash = _line_cache_hash(line_text, spk, emo_alpha)
        short_preview = (line_text[:55] + "...") if len(line_text) > 55 else line_text
        log(
            f" [{count + 1}/{total_lines}] Spk {spk} "
            f"({ac['tone_tag']}, rel={ac['rel_db']:+.1f}dB, alpha={emo_alpha:.2f}, win={available_dur:.1f}s): "
            f"{line_text}"
        )
        emit_progress(
            5,
            "IndexTTS-2.5",
            count + 1,
            total_lines,
            detail=f"Spk {spk}: {short_preview}",
            callback=progress_cb,
        )

        cache_valid = False
        if os.path.exists(raw_dub_path) and os.path.exists(raw_meta_path):
            try:
                with open(raw_meta_path, "r", encoding="utf-8") as mf:
                    cache_valid = json.load(mf).get("hash") == line_hash
            except Exception:
                cache_valid = False

        if not cache_valid:
            tts.infer(
                spk_audio_prompt=speaker_refs[spk],
                text=line_text,
                output_path=raw_dub_path,
                emo_audio_prompt=orig_emo_path,
                emo_alpha=emo_alpha,
                lang="EN",
            )
            if supports_duration_factor:
                gen_dur = len(trim_silence(AudioSegment.from_wav(raw_dub_path))) / 1000.0
                if gen_dur > available_dur * 1.15 and available_dur >= 0.8:
                    dur_factor = max(0.75, round(available_dur / gen_dur, 2))
                    log(f"    -> Re-pacing natively with duration_factor={dur_factor}")
                    tts.infer(
                        spk_audio_prompt=speaker_refs[spk],
                        text=line_text,
                        output_path=raw_dub_path,
                        emo_audio_prompt=orig_emo_path,
                        emo_alpha=emo_alpha,
                        duration_factor=dur_factor,
                        lang="EN",
                    )
            with open(raw_meta_path, "w", encoding="utf-8") as mf:
                json.dump({"hash": line_hash, "speaker": spk, "text": line_text}, mf)

        time_fit_audio(raw_dub_path, fitted_dub_path, available_dur)
        dubbed_seg = AudioSegment.from_wav(fitted_dub_path)

        if dubbed_seg.dBFS != float("-inf"):
            target_dbfs = float(np.clip(-16.0 + (ac["rel_db"] * 0.75), -24.0, -10.5))
            gain_db = float(np.clip(target_dbfs - dubbed_seg.dBFS, -8.0, 8.0))
            dubbed_seg = dubbed_seg.apply_gain(gain_db)

        final_dub_track = final_dub_track.overlay(dubbed_seg, position=start_ms)
        dubbed_windows.append((start_ms, max(end_ms, start_ms + len(dubbed_seg))))

    # ------------------------------------------------------------------
    # Stage 6/6: Non-Verbal Vocal Preservation, Sidechain BGM Ducking & Mux
    # ------------------------------------------------------------------
    stage_timings["5"] = round(time.time() - t_s5, 1)
    t_s6 = time.time()
    log("6/6: Preserving non-verbal vocals, ducking BGM & rendering final video...")
    emit_progress(6, "Mix & Mux", 0, 3, detail="Building non-verbal vocal track...", callback=progress_cb, stage_timings=stage_timings)

    dub_only_path = os.path.join(work_dir, "dub_hybrid_track.wav")
    final_dub_track.export(dub_only_path, format="wav")

    nv_seg = full_vocals[:total_ms]
    if len(nv_seg) < total_ms:
        nv_seg = nv_seg + AudioSegment.silent(duration=total_ms - len(nv_seg))
    nv_samples = np.array(nv_seg.get_array_of_samples(), dtype=np.float32).reshape(-1, nv_seg.channels)
    sr = nv_seg.frame_rate
    n_samples = len(nv_samples)
    pad_samples = int(0.100 * sr)
    fade_samples = int(0.040 * sr)

    muted_mask = np.zeros(n_samples, dtype=bool)
    for w_start_ms, w_end_ms in dubbed_windows:
        s_idx = max(0, int((w_start_ms / 1000.0) * sr) - pad_samples)
        e_idx = min(n_samples, int((w_end_ms / 1000.0) * sr) + pad_samples)
        muted_mask[s_idx:e_idx] = True

    env = np.full(n_samples, 0.85, dtype=np.float32)
    padded = np.concatenate(([False], muted_mask, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]

    for a, b in zip(starts, ends):
        env[a:b] = 0.0
        f_out = max(0, a - fade_samples)
        if a > f_out:
            env[f_out:a] = np.minimum(env[f_out:a], np.linspace(0.85, 0.0, a - f_out, dtype=np.float32))
        f_in = min(n_samples, b + fade_samples)
        if f_in > b:
            env[b:f_in] = np.minimum(env[b:f_in], np.linspace(0.0, 0.85, f_in - b, dtype=np.float32))

    nv_samples = np.clip(nv_samples * env[:, None], -32768, 32767).astype(np.int16)
    nv_out = nv_seg._spawn(nv_samples.tobytes())
    nonverbal_path = os.path.join(work_dir, "nonverbal_vocals.wav")
    nv_out.export(nonverbal_path, format="wav")

    emit_progress(6, "Mix & Mux", 1, 3, detail="Sidechain ducking BGM...", callback=progress_cb)
    final_audio_path = os.path.join(work_dir, "final_hybrid_mix.wav")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", bg_music_path,
            "-i", dub_only_path,
            "-i", nonverbal_path,
            "-filter_complex",
            "[0:a]volume=0.90[bgm];[1:a]asplit=2[sc][vox];[bgm][sc]sidechaincompress=threshold=0.02:ratio=3.5:attack=25:release=280[ducked];[ducked][vox][2:a]amix=inputs=3:duration=shortest:normalize=0[out]",
            "-map", "[out]",
            final_audio_path,
        ],
        check=True,
    )

    emit_progress(6, "Mix & Mux", 2, 3, detail="Muxing final MP4...", callback=progress_cb)
    video_cmd = ["ffmpeg", "-y"]
    if test_seconds > 0:
        video_cmd.extend(["-t", str(test_seconds)])
    video_cmd.extend(
        [
            "-i", resolved_video,
            "-i", final_audio_path,
            "-c:v", "copy",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            output_video,
        ]
    )
    subprocess.run(video_cmd, check=True)
    log(f"\nSUCCESS! Dubbed video saved locally at: {output_video}")

    drive_out_path = ""
    if os.path.exists(drive_ai_dir):
        drive_out_dir = os.path.join(drive_ai_dir, "output")
        os.makedirs(drive_out_dir, exist_ok=True)
        drive_out_path = os.path.join(drive_out_dir, os.path.basename(output_video))
        shutil.copy2(output_video, drive_out_path)
        log(f"Auto-saved to Google Drive: {drive_out_path}")

    stage_timings["6"] = round(time.time() - t_s6, 1)
    _print_timing_summary(stage_timings, time.time() - t_pipeline_start)
    emit_progress(6, "Mix & Mux", 3, 3, percent=100, detail="Render complete", callback=progress_cb, stage_timings=stage_timings)
    return {
        "status": "completed",
        "video_stem": video_stem,
        "output_video": output_video,
        "drive_output_video": drive_out_path,
        "script_path": editable_script_path,
        "stage_timings": stage_timings,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Video Dubbing Studio Pipeline")
    parser.add_argument(
        "--test-seconds",
        type=float,
        default=0.0,
        help="Render only the first N seconds for a fast preview (0 = full video)",
    )
    parser.add_argument(
        "--input-video",
        type=str,
        default="",
        help="Path to the input video file (falls back to /content/input/*.*)",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Run Stages 1-4 only and save editable_script.json for review",
    )
    parser.add_argument(
        "--resume-from-script",
        type=str,
        default="",
        help="Path to an edited script JSON to run Stages 5-6",
    )
    parser.add_argument(
        "--script-source",
        type=str,
        choices=["auto", "ocr", "audio"],
        default="auto",
        help="Script extraction source: auto (default), ocr (burned-in subs), or audio (Whisper)",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = build_arg_parser().parse_args()
    run_pipeline(
        input_video=args.input_video,
        test_seconds=args.test_seconds,
        extract_only=args.extract_only,
        resume_from_script=args.resume_from_script,
        script_source=args.script_source,
    )


if __name__ == "__main__":
    main()
