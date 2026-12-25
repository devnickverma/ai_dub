"""Universal, resume-safe, non-destructive dubbing runner (all video categories).

Supports:
  - Tier 1: Soft/embedded text subtitles (ffprobe -> ffmpeg extract)
  - Tier 2: Burned-in subtitle collages (1.5 fps crop, blank/low-contrast drop, 2x3 q=92 sheets)
  - Tier 3: Audio-only fallback (podcasts/talks/unsubtitled clips)
  - Cross-chunk Speaker Registry (speaker_registry.json) + chunk_XX.json resume checkpoints
  - Literal-first translation + audited 2-pass timing (timing_audit.json)
  - Hard non-empty + RMS TTS guard + zero-bleed mux + english_dub.srt + qa_dub_local.py
"""

import argparse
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
from PIL import Image, ImageDraw, ImageFont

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
_LAST_GEMINI_CALL_TS = 0.0
_EXHAUSTED_RPD_MODELS: set[str] = set()


def rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def _pace_gemini(min_spacing: float = 4.6) -> None:
    global _LAST_GEMINI_CALL_TS
    now = time.monotonic()
    wait = min_spacing - (now - _LAST_GEMINI_CALL_TS)
    if wait > 0:
        time.sleep(wait)
    _LAST_GEMINI_CALL_TS = time.monotonic()


def _gemini_client(gemini_key: str, timeout_ms: int = 75_000) -> genai.Client:
    return genai.Client(
        api_key=gemini_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _fmt_ts_ms(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def _fmt_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _wav_dur_and_rms(wav_bytes: bytes) -> tuple[float, float]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    trimmed = dubbing_service._trim_tts_silence_42db(arr, sr, pad_ms=15)
    dur = round(len(trimmed) / float(sr), 3)
    rms_db = round(20.0 * np.log10(float(np.sqrt(np.mean(trimmed * trimmed) + 1e-12)) + 1e-12), 2) if trimmed.size else -90.0
    return dur, rms_db


def _extract_soft_subtitles(src_video: Path, work_dir: Path) -> list[dict[str, Any]]:
    """Tier 1: probe embedded text subtitles and extract SRT if available."""
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries", "stream=index,codec_name", "-of", "json", str(src_video)],
        capture_output=True,
        text=True,
    )
    streams = json.loads(res.stdout).get("streams", []) if res.returncode == 0 and res.stdout else []
    text_codecs = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
    text_streams = [s for s in streams if str(s.get("codec_name") or "").lower() in text_codecs]
    if not text_streams:
        return []

    srt_path = work_dir / "embedded_subs.srt"
    ex = subprocess.run(["ffmpeg", "-y", "-i", str(src_video), "-map", "0:s:0", str(srt_path)], capture_output=True)
    if ex.returncode != 0 or not srt_path.is_file():
        return []

    cues: list[dict[str, Any]] = []
    blocks = re.split(r"\r?\n\r?\n", srt_path.read_text(encoding="utf-8", errors="ignore").strip())
    ts_re = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            m = ts_re.search(ln)
            if m:
                st = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
                en = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
                txt = re.sub(r"<[^>]+>", "", " ".join(lines[i + 1 :])).strip()
                if txt:
                    cues.append({"start_sec": round(st, 3), "end_sec": round(en, 3), "text": txt})
                break
    return cues


def _sweep_burned_in_subtitles(src_video: Path, work_dir: Path, max_sweep_sec: float = 60.0) -> int:
    """Fast 1-fps bottom-band sweep to detect whether burned-in subtitles exist."""
    sweep_dir = work_dir / "router_sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-t",
            f"{max_sweep_sec:.2f}",
            "-i",
            str(src_video),
            "-vf",
            "fps=1.0,crop=iw:ih*0.22:0:ih*0.76",
            str(sweep_dir / "sw_%04d.png"),
        ],
        capture_output=True,
        check=True,
    )
    nonblank = 0
    for f in sorted(sweep_dir.glob("sw_*.png")):
        with Image.open(f) as im:
            g = np.asarray(im.convert("L").resize((240, 48)), dtype=np.float32)
        if _has_subtitle_text(g):
            nonblank += 1
    return nonblank


def _has_subtitle_text(gray_arr: np.ndarray) -> bool:
    """Drop near-blank / low-contrast / non-text tiles (require crisp bright text + horizontal char edges)."""
    p50 = float(np.percentile(gray_arr, 50))
    p99 = float(np.percentile(gray_arr, 99))
    bright_frac = float(np.mean(gray_arr > 200.0))
    horiz_edges = float(np.mean(np.abs(np.diff(gray_arr, axis=1)) > 32.0))
    return horiz_edges >= 0.015 and ((p99 >= 175.0 and (p99 - p50) >= 45.0) or bright_frac >= 0.008)


def build_chunk_collages(
    src_video: Path,
    chunk_start: float,
    chunk_dur: float,
    sheets_dir: Path,
    work_dir: Path,
    chunk_idx: int,
) -> tuple[list[Path], dict[str, Any]]:
    """Tier 2: crop bottom subtitle band at 1.5 fps, drop near-blank tiles, dedup, pack 2x3 q=92."""
    sheets_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = work_dir / f"sub_crops_{chunk_idx:02d}"
    crops_dir.mkdir(parents=True, exist_ok=True)

    fps = 1.5
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{chunk_start:.3f}",
            "-t",
            f"{chunk_dur:.3f}",
            "-i",
            str(src_video),
            "-vf",
            f"fps={fps},crop=iw:ih*0.22:0:ih*0.76",
            str(crops_dir / "crop_%04d.png"),
        ],
        capture_output=True,
        check=True,
    )
    crop_files = sorted(crops_dir.glob("crop_*.png"))
    blank_dropped = 0
    tiles: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None

    for idx, cf in enumerate(crop_files):
        t_abs = round(chunk_start + idx / fps, 2)
        with Image.open(cf) as im:
            g = np.asarray(im.convert("L").resize((240, 48)), dtype=np.float32)
        if not _has_subtitle_text(g):
            blank_dropped += 1
            continue
        if prev_gray is None or (t_abs - tiles[-1]["end_sec"]) > 0.9:
            tiles.append({"path": cf, "start_sec": t_abs, "end_sec": round(t_abs + 1.0 / fps, 2)})
            prev_gray = g
        else:
            mad = float(np.mean(np.abs(g - prev_gray)))
            if mad < 8.5:
                tiles[-1]["end_sec"] = round(t_abs + 1.0 / fps, 2)
            else:
                tiles.append({"path": cf, "start_sec": t_abs, "end_sec": round(t_abs + 1.0 / fps, 2)})
                prev_gray = g

    if not tiles:
        return [], {
            "fps": fps,
            "raw_frames": len(crop_files),
            "blank_dropped": blank_dropped,
            "dedup_tiles": 0,
            "sheets": [],
        }

    sample_im = Image.open(tiles[0]["path"])
    tw, th = sample_im.size
    sample_im.close()
    font = ImageFont.load_default()

    sheet_paths: list[Path] = []
    sheets_meta: list[dict[str, Any]] = []
    per_sheet = 6
    cols, rows, pad = 2, 3, 8

    for s_idx in range(0, len(tiles), per_sheet):
        batch = tiles[s_idx : s_idx + per_sheet]
        sheet_num = (s_idx // per_sheet) + 1
        canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (16, 18, 22))
        tile_entries: list[dict[str, Any]] = []
        for local_i, tile in enumerate(batch):
            global_num = s_idx + local_i + 1
            x0 = pad + (local_i % cols) * (tw + pad)
            y0 = pad + (local_i // cols) * (th + pad)
            with Image.open(tile["path"]) as tim:
                tim_rgb = tim.convert("RGB")
                draw = ImageDraw.Draw(tim_rgb)
                label = f"#{global_num} {_fmt_ts_ms(tile['start_sec'])} - {_fmt_ts_ms(tile['end_sec'])}"
                draw.rectangle([0, 0, min(tw, len(label) * 7 + 16), 20], fill=(10, 12, 18))
                draw.text((6, 4), label, fill=(255, 235, 130), font=font)
                canvas.paste(tim_rgb, (x0, y0))
            tile_entries.append({"tile": global_num, "start_sec": tile["start_sec"], "end_sec": tile["end_sec"]})

        sp = sheets_dir / f"c{chunk_idx:02d}_sheet_{sheet_num:02d}.jpg"
        canvas.save(sp, format="JPEG", quality=92)
        sheet_paths.append(sp)
        sheets_meta.append({"sheet": sp.name, "tiles": tile_entries})

    meta = {
        "fps": fps,
        "raw_frames": len(crop_files),
        "blank_dropped": blank_dropped,
        "dedup_tiles": len(tiles),
        "sheets": sheets_meta,
    }
    return sheet_paths, meta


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


def analyze_chunk(
    gemini_key: str,
    chunk_mp3: Path,
    sheet_paths: list[Path],
    soft_cues: list[dict[str, Any]],
    chunk_idx: int,
    total_chunks: int,
    chunk_start: float,
    chunk_dur: float,
    registry: dict[str, dict[str, Any]],
    strict_literal: bool,
    models: tuple[str, ...],
) -> tuple[dict[str, Any], str]:
    client = _gemini_client(gemini_key, timeout_ms=75_000)
    uploaded = client.files.upload(file=str(chunk_mp3))
    try:
        for _ in range(20):
            state = getattr(getattr(uploaded, "state", None), "name", None) or str(getattr(uploaded, "state", ""))
            if state in ("ACTIVE", ""):
                break
            if state == "FAILED":
                raise RuntimeError("Gemini audio upload FAILED")
            time.sleep(1.0)
            uploaded = client.files.get(name=uploaded.name)

        image_parts = [types.Part.from_bytes(data=sp.read_bytes(), mime_type="image/jpeg") for sp in sheet_paths]
        reg_json = json.dumps(list(registry.values()), ensure_ascii=False)
        soft_txt = json.dumps(soft_cues, ensure_ascii=False) if soft_cues else "None"
        tier_note = (
            f"Soft subtitles for this window: {soft_txt}"
            if soft_cues
            else (
                "Timestamped 2x3 subtitle-band collages attached (timestamps shown on each tile are absolute video times)."
                if sheet_paths
                else "No subtitles present (audio-only mode): transcribe & translate directly from the audio stem."
            )
        )
        literal_rule = (
            "STRICT LITERAL FIDELITY: `english_dub_text` MUST stay faithful to `subtitle_text_seen`. "
            "Never invent words not in the subtitle/audio (e.g., never invent 'lapdog' or 'hunter'), and never replace 'four-leaf grimoire' with 'two grimoires' unless actually spoken/shown."
            if strict_literal or sheet_paths or soft_cues
            else "Keep `english_dub_text` faithful and natural to the spoken audio."
        )
        prompt = (
            f"You are an expert ADR dubbing director processing chunk #{chunk_idx} "
            f"(absolute window {chunk_start:.2f}s to {chunk_start + chunk_dur:.2f}s; audio chunk local time 0.00s to {chunk_dur:.2f}s).\n"
            f"Existing Speaker Registry (REUSE these exact speaker_ids when the voice matches): {reg_json}\n"
            f"{tier_note}\n"
            f"{literal_rule}\n"
            "Return ONLY strict JSON with absolute video timestamps (`start_sec`, `end_sec` in "
            f"[{chunk_start:.2f}, {chunk_start + chunk_dur:.2f}]):\n"
            "{\n"
            '  "scene_context": {"summary": "...", "genre_mood": "...", "proper_nouns": ["..."]},\n'
            '  "speakers": [{"speaker_id": "Speaker 0", "gender": "male|female|child|unknown", "age_group": "child|teen|young_adult|adult|elder", "is_narrator": true|false, "voice_description": "...", "suggested_tts_role": "narrator_male|narrator_female|adult_male|young_male|adult_female|young_female|child"}],\n'
            '  "segments": [{"start_sec": 0.0, "end_sec": 4.9, "speaker_id": "Speaker 0", "subtitle_text_seen": "...", "english_dub_text": "...", "emotion": "calm|excited|warm|serious"}]\n'
            "}"
        )
        contents = [uploaded, *image_parts, prompt]
        for model_name in models:
            if model_name in _EXHAUSTED_RPD_MODELS:
                continue
            for attempt in range(2):
                _pace_gemini(4.6)
                t0 = time.perf_counter()
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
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
                    el = round(time.perf_counter() - t0, 2)
                    print(f"[chunk {chunk_idx+1}/{total_chunks}] model={model_name} elapsed={el}s segs={len(parsed.get('segments') or [])}", flush=True)
                    return parsed, model_name
                except Exception as exc:
                    msg = repr(exc).lower()
                    el = round(time.perf_counter() - t0, 2)
                    print(f"[chunk {chunk_idx+1}/{total_chunks}] model={model_name} attempt={attempt+1} elapsed={el}s err={type(exc).__name__}", flush=True)
                    if "429" in msg or "resource_exhausted" in msg:
                        if "perday" in msg or "daily" in msg or "rpd" in msg:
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


def rewrite_shorter_line(
    gemini_key: str,
    subtitle_seen: str,
    current_en: str,
    slot_sec: float,
    raw_dur: float,
    models: tuple[str, ...],
) -> str:
    client = _gemini_client(gemini_key, timeout_ms=30_000)
    target_words = max(2, int(round(slot_sec * 2.5)))
    prompt = (
        f"Tighten this English dubbing line so it speaks in {slot_sec:.2f}s (currently {raw_dur:.2f}s, ~{target_words} words max). "
        "Stay literally faithful to the subtitle/meaning and preserve proper nouns. Output ONLY the rewritten English line.\n"
        f"Subtitle: {subtitle_seen}\nCurrent English: {current_en}"
    )
    for model_name in models:
        if model_name in _EXHAUSTED_RPD_MODELS:
            continue
        _pace_gemini(4.6)
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            txt = (getattr(resp, "text", None) or "").strip().strip('"').strip("'")
            if txt:
                return txt
        except Exception:
            continue
    return current_en


async def synth_guarded_tts(deepgram_key: str, text: str, voice_id: str, page_num: int) -> tuple[bytes, float, float]:
    """Hard non-empty + RMS guard: up to 2 retries (2s, 5s); never silently drop to dead air."""
    for attempt in range(3):
        try:
            wav_bytes, _, _ = await asyncio.wait_for(
                deepgram_service.synthesize_deepgram_flux_detailed(
                    deepgram_key, text, voice_id=voice_id, speed=1.0, expressivity=0, page_number=page_num
                ),
                timeout=25.0,
            )
            if len(wav_bytes) >= 1024:
                dur, rms_db = _wav_dur_and_rms(wav_bytes)
                if rms_db > -55.0 and dur >= 0.12:
                    return wav_bytes, dur, rms_db
                print(f"[TTS_WARN] seg {page_num} near-silent (dur={dur}s rms={rms_db}dB), retrying...", flush=True)
            else:
                print(f"[TTS_WARN] seg {page_num} <1KB ({len(wav_bytes)}B), retrying...", flush=True)
        except Exception as exc:
            print(f"[TTS_WARN] seg {page_num} attempt {attempt+1}: {type(exc).__name__}", flush=True)
        if attempt < 2:
            await asyncio.sleep(2.0 if attempt == 0 else 5.0)
    raise RuntimeError(f"Hard TTS guard failed for seg {page_num}: {text!r}")


async def main() -> None:
    t_start = time.perf_counter()
    ap = argparse.ArgumentParser(description="Universal zero-manual-config auto-routing dubbing runner.")
    ap.add_argument("--input", required=True, help="Path to source video")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--stems-dir", default=None, help="Optional existing stems/ dir to reuse")
    ap.add_argument("--max-chunks", type=int, default=0, help="Optional max 60s chunks to process (0 = all)")
    ap.add_argument("--strict-literal-subs", action="store_true", help="Alias for --literal-verbatim (default ON)")
    ap.add_argument("--literal-verbatim", dest="literal_verbatim", action="store_true", default=True, help="Preserve subtitle_text_seen verbatim (default ON)")
    ap.add_argument("--no-literal-verbatim", dest="literal_verbatim", action="store_false", help="Allow overflow rewriting on non-tail cues")
    ap.add_argument("--allow-flash-fallback", action="store_true", help="Allow 3.8/3.6 Flash fallback if both lite models fail")
    ap.add_argument("--no-checkpoints", action="store_true", help="Remove temporary chunks/ and work/ dirs after completion")
    ap.add_argument("--baseline", default=None, help="Optional baseline qa_summary.json for QA diff")
    args = ap.parse_args()

    src_video = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    stems_dir = Path(args.stems_dir).resolve() if args.stems_dir else (out_dir / "stems")
    work_dir = out_dir / "work"
    segs_dir = work_dir / "segments"
    chunks_dir = out_dir / "chunks"
    sheets_dir = out_dir / "sheets"
    segs_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    vocals_wav = stems_dir / "vocals.wav"
    no_vocals_wav = stems_dir / "no_vocals.wav"
    if not vocals_wav.is_file() or not no_vocals_wav.is_file():
        src_44k = work_dir / "source_44k.wav"
        separation_service.extract_44k_stereo_audio(src_video, src_44k)
        separation_service.separate_vocals_and_bgm(src_44k, vocals_wav, no_vocals_wav)

    db = SessionLocal()
    try:
        integ = db.query(UserIntegration).filter(UserIntegration.gemini_key_encrypted.isnot(None), UserIntegration.deepgram_key_encrypted.isnot(None)).first()
        gemini_key = decrypt_secret(integ.gemini_key_encrypted)
        deepgram_key = decrypt_secret(integ.deepgram_key_encrypted)
    finally:
        db.close()

    models = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash") if args.allow_flash_fallback else ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
    src_dur = video_service.probe_media_duration(src_video) or 45.0
    literal_verbatim = bool(args.literal_verbatim or args.strict_literal_subs)

    # Automatic Pipeline Router (Zero Manual Config)
    soft_cues = _extract_soft_subtitles(src_video, work_dir)
    sweep_nonblank = 0
    if soft_cues:
        pipeline_mode = "soft_sub_mode"
    else:
        sweep_nonblank = _sweep_burned_in_subtitles(src_video, work_dir, max_sweep_sec=min(60.0, src_dur))
        pipeline_mode = "collage_ocr_mode" if sweep_nonblank >= 2 else "audio_first_mode"

    manifest_path = out_dir / "run_manifest.json"
    manifest: dict[str, Any] = {
        "pipeline_mode": pipeline_mode,
        "source_video": str(src_video),
        "source_duration_sec": round(src_dur, 3),
        "soft_sub_count": len(soft_cues),
        "sweep_nonblank_count": sweep_nonblank,
        "literal_verbatim": literal_verbatim,
        "models": list(models),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ROUTER] pipeline_mode={pipeline_mode} soft_subs={len(soft_cues)} sweep_nonblank={sweep_nonblank} literal_verbatim={literal_verbatim}", flush=True)

    chunk_len = 60.0
    chunk_windows: list[tuple[int, float, float]] = []
    cur, cidx = 0.0, 0
    while cur < src_dur - 0.3:
        cd = min(chunk_len, src_dur - cur)
        chunk_windows.append((cidx, cur, cd))
        cur += chunk_len
        cidx += 1
    if args.max_chunks > 0:
        chunk_windows = chunk_windows[: args.max_chunks]
    total_chunks = len(chunk_windows)

    reg_path = out_dir / "speaker_registry.json"
    registry: dict[str, dict[str, Any]] = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.is_file() else {}
    used_voices: set[str] = {str(v["voice_id"]) for v in registry.values() if v.get("voice_id")}

    all_raw_segments: list[dict[str, Any]] = []
    total_raw_frames = 0
    total_blank_dropped = 0
    total_dedup_tiles = 0
    all_sheets_meta: list[dict[str, Any]] = []

    for chunk_idx, cursor, cdur in chunk_windows:
        ckpt_path = chunks_dir / f"chunk_{chunk_idx:02d}.json"
        res: dict[str, Any] | None = None
        if ckpt_path.is_file():
            try:
                cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("segments"):
                    res = cached
                    print(f"[chunk {chunk_idx+1}/{total_chunks}] resumed from {ckpt_path.name}", flush=True)
            except Exception:
                res = None

        if res is None:
            sheet_paths: list[Path] = []
            chunk_soft = [c for c in soft_cues if cursor - 0.5 <= c["start_sec"] <= cursor + cdur + 0.5] if pipeline_mode == "soft_sub_mode" else []
            if pipeline_mode == "collage_ocr_mode":
                sheet_paths, cmeta = build_chunk_collages(src_video, cursor, cdur, sheets_dir, work_dir, chunk_idx)
                total_raw_frames += cmeta["raw_frames"]
                total_blank_dropped += cmeta["blank_dropped"]
                total_dedup_tiles += cmeta["dedup_tiles"]
                all_sheets_meta.extend(cmeta["sheets"])

            cmp3 = work_dir / f"chunk_{chunk_idx:02d}.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{cursor:.3f}", "-t", f"{cdur:.3f}", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(cmp3)],
                capture_output=True,
                check=True,
            )
            res, m_used = analyze_chunk(
                gemini_key, cmp3, sheet_paths, chunk_soft, chunk_idx, total_chunks, cursor, cdur, registry, literal_verbatim, models
            )
            if res.get("segments"):
                res["_model_used"] = m_used
                ckpt_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

        for spk in res.get("speakers") or []:
            sid = str(spk.get("speaker_id") or "").strip()
            if sid and sid not in registry:
                vid = auto_assign_distinct_voice(spk, used_voices)
                registry[sid] = {
                    "speaker_id": sid,
                    "gender": str(spk.get("gender") or "male").lower(),
                    "age_group": str(spk.get("age_group") or "adult").lower(),
                    "is_narrator": bool(spk.get("is_narrator")),
                    "timbre_notes": str(spk.get("voice_description") or ""),
                    "suggested_tts_role": str(spk.get("suggested_tts_role") or ""),
                    "voice_id": vid,
                }
        reg_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")

        for seg in res.get("segments") or []:
            st = max(cursor, float(seg.get("start_sec", cursor)))
            en = min(cursor + cdur, max(st + 0.25, float(seg.get("end_sec", st + 0.8))))
            txt_en = str(seg.get("english_dub_text") or "").strip()
            if not txt_en or st >= src_dur - 0.15:
                continue
            sid = str(seg.get("speaker_id") or "Speaker 0")
            vid = registry.get(sid, {}).get("voice_id") or "flux-cliff-en"
            all_raw_segments.append(
                {
                    "start": round(st, 3),
                    "end": round(min(src_dur, en), 3),
                    "speaker_id": sid,
                    "voice_id": vid,
                    "subtitle_text_seen": str(seg.get("subtitle_text_seen") or "").strip(),
                    "english_dub_text": txt_en,
                    "emotion": str(seg.get("emotion") or "neutral"),
                }
            )

    (sheets_dir / "sheets_meta.json").write_text(
        json.dumps(
            {
                "pipeline_mode": pipeline_mode,
                "raw_frames": total_raw_frames,
                "blank_dropped": total_blank_dropped,
                "dedup_tiles": total_dedup_tiles,
                "sheets": all_sheets_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Anti-skip timeline reconciliation & soft-sub boundary preservation
    reconciled_added = 0
    warned_cues: list[dict[str, Any]] = []
    if pipeline_mode == "soft_sub_mode" and soft_cues:
        # Preserve exact SRT/ASS cue boundaries without merging across silences
        preserved: list[dict[str, Any]] = []
        default_sid = next(iter(registry.keys()), "Speaker 0")
        for cue in soft_cues:
            cst, cen = float(cue["start_sec"]), float(cue["end_sec"])
            if cst >= src_dur - 0.15:
                continue
            matched = [s for s in all_raw_segments if not (s["end"] < cst + 0.1 or s["start"] > cen - 0.1)]
            sid = matched[0]["speaker_id"] if matched else default_sid
            vid = registry.get(sid, {}).get("voice_id", "flux-cliff-en")
            preserved.append(
                {
                    "start": round(cst, 3),
                    "end": round(min(src_dur, max(cst + 0.25, cen)), 3),
                    "speaker_id": sid,
                    "voice_id": vid,
                    "subtitle_text_seen": cue["text"],
                    "english_dub_text": cue["text"],
                    "emotion": matched[0]["emotion"] if matched else "neutral",
                }
            )
        all_raw_segments = preserved
        reconciled_added = len(preserved)
    elif pipeline_mode == "collage_ocr_mode" and all_sheets_meta:
        for sh in all_sheets_meta:
            for tl in sh.get("tiles", []):
                tst, ten = float(tl["start_sec"]), float(tl["end_sec"])
                if (ten - tst) >= 0.9:
                    overlaps = any(not (s["end"] < tst + 0.15 or s["start"] > ten - 0.15) for s in all_raw_segments)
                    if not overlaps:
                        warned_cues.append({"tile": tl["tile"], "start_sec": tst, "end_sec": ten, "reason": "tile_without_segment"})

    all_raw_segments.sort(key=lambda s: s["start"])
    segments: list[dict[str, Any]] = []
    for seg in all_raw_segments:
        if literal_verbatim and seg.get("subtitle_text_seen"):
            seg["english_dub_text"] = seg["subtitle_text_seen"]
        seg["index"] = len(segments)
        seg["slot_sec"] = round(seg["end"] - seg["start"], 2)
        segments.append(seg)
    manifest["reconciled_segment_count"] = len(segments)
    manifest["reconciled_added"] = reconciled_added
    manifest["dropped_or_warned_cues"] = warned_cues
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for i in range(len(segments) - 1):
        if segments[i]["end"] > segments[i + 1]["start"] - 0.02:
            segments[i]["end"] = round(max(segments[i]["start"] + 0.20, segments[i + 1]["start"] - 0.02), 3)
            segments[i]["slot_sec"] = round(segments[i]["end"] - segments[i]["start"], 2)

    # Tight burned-in pacing guard: nudge tight cue slightly left into preceding silence before high-WPS warning
    for i, seg in enumerate(segments):
        words = len([w for w in seg["english_dub_text"].split() if w.strip()])
        if seg["slot_sec"] > 0 and (words / seg["slot_sec"]) > 4.2:
            prev_end = segments[i - 1]["end"] + 0.05 if i > 0 else 0.0
            avail_left = max(0.0, seg["start"] - prev_end)
            nudge = min(0.60, avail_left)
            if nudge >= 0.08:
                seg["start"] = round(seg["start"] - nudge, 3)
                seg["slot_sec"] = round(seg["end"] - seg["start"], 2)

    # Forbid flipping closing/tail segment to different gender without explicit female reaction
    if len(segments) >= 2:
        last, prev = segments[-1], segments[-2]
        last_g = registry.get(last["speaker_id"], {}).get("gender", "male")
        prev_g = registry.get(prev["speaker_id"], {}).get("gender", "male")
        low_txt = f"{last['english_dub_text']} {last['subtitle_text_seen']}".lower()
        if last_g in ("female", "child") and prev_g == "male" and (last["end"] - last["start"]) <= 2.0 and not any(t in low_txt for t in FEMALE_REACTION_TOKENS):
            last["speaker_id"] = prev["speaker_id"]
            last["voice_id"] = prev["voice_id"]

    orig_rms_dbs, clip_ref_db = dubbing_service.compute_segment_orig_rms_db(vocals_wav, segments)

    # Audited 2-pass TTS
    seg_wav_paths: list[Path] = [segs_dir / f"seg_{i:04d}.wav" for i in range(len(segments))]
    sem = asyncio.Semaphore(2)
    timing_audit: list[dict[str, Any]] = [{} for _ in range(len(segments))]

    async def process_seg(idx: int) -> None:
        async with sem:
            seg = segments[idx]
            slot_sec = float(seg["slot_sec"])
            wp = seg_wav_paths[idx]
            if wp.is_file() and wp.stat().st_size >= 1024:
                wav_bytes = wp.read_bytes()
                raw_dur, _ = _wav_dur_and_rms(wav_bytes)
            else:
                wav_bytes, raw_dur, _ = await synth_guarded_tts(deepgram_key, seg["english_dub_text"], seg["voice_id"], idx + 1)

            before_text = seg["english_dub_text"]
            after_text = before_text
            rewrite_reason = "none"
            is_tail_cue = (idx == len(segments) - 1) or (float(seg["end"]) >= src_dur - 2.0)
            if raw_dur > slot_sec * 1.15:
                if is_tail_cue:
                    rewrite_reason = f"disabled_tail_cue_overflow_{raw_dur:.2f}s_gt_{slot_sec:.2f}s"
                elif literal_verbatim:
                    rewrite_reason = f"skipped_literal_verbatim_{raw_dur:.2f}s_gt_{slot_sec:.2f}s"
                else:
                    tight = await asyncio.to_thread(
                        rewrite_shorter_line, gemini_key, seg["subtitle_text_seen"], before_text, slot_sec, raw_dur, models
                    )
                    if tight and tight != before_text:
                        t_bytes, t_dur, _ = await synth_guarded_tts(deepgram_key, tight, seg["voice_id"], idx + 1)
                        if t_dur < raw_dur:
                            wav_bytes, raw_dur, after_text = t_bytes, t_dur, tight
                            rewrite_reason = f"overflow_raw_{raw_dur:.2f}s_gt_slot_{slot_sec:.2f}s"

            wp.write_bytes(wav_bytes)
            seg["final_text"] = after_text
            timing_audit[idx] = {
                "index": idx,
                "time": f"{seg['start']:.2f}-{seg['end']:.2f}s",
                "slot_sec": slot_sec,
                "before_text": before_text,
                "after_text": after_text,
                "rewrite_reason": rewrite_reason,
                "raw_tts_dur": raw_dur,
            }

    await asyncio.gather(*(process_seg(i) for i in range(len(segments))))

    final_mp4 = out_dir / "final_dubbed.mp4"
    seg_items = [
        {"wav_path": str(seg_wav_paths[i]), "start_sec": segments[i]["start"], "end_sec": segments[i]["end"], "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None}
        for i in range(len(segments))
    ]
    final_dur = dubbing_service.build_final_dubbed_video(
        src_video, seg_items, final_mp4, work_dir, bg_volume=0.8, has_source_audio=True, clip_ref_db=clip_ref_db, no_vocals_wav=no_vocals_wav
    )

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
        f"# Universal Auto-Routing Dub — `{out_dir.name}`",
        "",
        f"- Mode: `{pipeline_mode}` | Raw frames: `{total_raw_frames}` | Blank dropped: `{total_blank_dropped}` | Dedup tiles: `{total_dedup_tiles}` | Sheets: `{len(all_sheets_meta)}`",
        "",
        "## Speaker Registry",
        "",
        "| Speaker | Gender | Age Group | Narrator | Voice ID | Timbre Notes |",
        "|---|---|---|---|---|---|",
    ]
    for spk in registry.values():
        md_lines.append(f"| {spk['speaker_id']} | {spk['gender']} | {spk['age_group']} | {spk['is_narrator']} | {spk['voice_id']} | {spk['timbre_notes'].replace('|', '/')} |")
    md_lines.extend(["", "## Segments", "", "| # | Time | Speaker | Voice | Tempo | Subtitle Seen | Adapted EN |", "|---|---|---|---|---|---|---|"])
    for i, s in enumerate(segments):
        md_lines.append(f"| {i} | {s['start']:.2f}-{s['end']:.2f}s | {s['speaker_id']} | {s['voice_id']} | {timing_audit[i]['tempo']} | {s['subtitle_text_seen'].replace('|', '/')} | {s['final_text'].replace('|', '/')} |")
    (out_dir / "transcript_and_dub.md").write_text("\n".join(md_lines), encoding="utf-8")

    qa_res = qa_dub_local.run_qa(
        run_dir=out_dir,
        source_video=src_video,
        dubbed_video=final_mp4,
        no_vocals_wav=no_vocals_wav,
        vocals_wav=vocals_wav,
        baseline_path=Path(args.baseline) if args.baseline else None,
    )
    if args.no_checkpoints:
        import shutil
        for tmp_d in (chunks_dir, work_dir):
            if tmp_d.is_dir():
                shutil.rmtree(tmp_d, ignore_errors=True)
    print(f"UNIVERSAL_DUB_OK dur={final_dur:.3f}s total={round(time.perf_counter()-t_start, 2)}s QA={qa_res['overall']} blank_dropped={total_blank_dropped} dedup={total_dedup_tiles}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
