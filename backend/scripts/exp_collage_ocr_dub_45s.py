"""Standalone 45s experiment: 2x3 Timestamped Subtitle-Band Collages + Isolated Audio Stem.

Reads:
  - output/milestone1_45s_test/source_45s.mp4
  - output/debug_rebuild_45s/stems/vocals.wav
  - output/debug_rebuild_45s/stems/no_vocals.wav

Writes strictly into output/gemini_collage_45s/ without modifying any existing files.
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
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal
from app.models.entities import UserIntegration
from app.services import deepgram_service, dubbing_service

ROLE_VOICE_POOLS: dict[str, list[str]] = {
    "young_female": ["flux-kelsey-en", "flux-priya-en"],
    "child": ["flux-kelsey-en", "flux-priya-en"],
    "adult_female": ["flux-elise-en", "flux-meena-en", "flux-sharon-en"],
    "narrator_female": ["flux-elise-en", "flux-meena-en"],
    "young_male": ["flux-wade-en", "flux-naveen-en", "flux-tanner-en"],
    "adult_male": ["flux-conor-en", "flux-cliff-en"],
    "narrator_male": ["flux-cliff-en", "flux-conor-en"],
}

GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
)
FEMALE_REACTION_TOKENS = ("yes", "yeah", "okay", "ok", "got it", "right", "はい", "うん", "わかった")
_LAST_GEMINI_CALL_TS = 0.0


def rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def _pace_gemini(min_spacing: float = 4.6) -> None:
    global _LAST_GEMINI_CALL_TS
    now = time.monotonic()
    wait = min_spacing - (now - _LAST_GEMINI_CALL_TS)
    if wait > 0:
        time.sleep(wait)
    _LAST_GEMINI_CALL_TS = time.monotonic()


def _gemini_client(gemini_key: str, timeout_ms: int = 60_000) -> genai.Client:
    return genai.Client(
        api_key=gemini_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _fmt_ts_short(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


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


def check_embedded_subtitles(src_video: Path) -> list[dict[str, Any]]:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries", "stream=index,codec_name:stream_tags=language", "-of", "json", str(src_video)],
        capture_output=True,
        text=True,
    )
    streams = json.loads(res.stdout).get("streams", []) if res.returncode == 0 and res.stdout else []
    print(f"[SUBTITLE_PROBE] embedded_subtitle_streams={len(streams)} ({streams})", flush=True)
    return streams


def build_subtitle_collages(src_video: Path, sheets_dir: Path, work_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    """Crop bottom subtitle band at 1.5 fps, deduplicate, stamp timestamps, pack 2x3 sheets at q=92."""
    sheets_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = work_dir / "sub_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    fps = 1.5
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src_video), "-vf", f"fps={fps},crop=iw:ih*0.22:0:ih*0.76", str(crops_dir / "crop_%04d.png")],
        capture_output=True,
        check=True,
    )
    crop_files = sorted(crops_dir.glob("crop_*.png"))
    if not crop_files:
        raise RuntimeError("No subtitle band crops generated.")

    # Deduplicate consecutive frames using grayscale mean-abs-diff on bright/subtitle-weighted pixels
    tiles: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    for idx, cf in enumerate(crop_files):
        t_sec = round(idx / fps, 2)
        with Image.open(cf) as im:
            g = np.asarray(im.convert("L").resize((240, 48)), dtype=np.float32)
        if prev_gray is None:
            tiles.append({"path": cf, "start_sec": t_sec, "end_sec": round(t_sec + 1.0 / fps, 2)})
            prev_gray = g
        else:
            mad = float(np.mean(np.abs(g - prev_gray)))
            if mad < 8.5:
                tiles[-1]["end_sec"] = round(t_sec + 1.0 / fps, 2)
            else:
                tiles.append({"path": cf, "start_sec": t_sec, "end_sec": round(t_sec + 1.0 / fps, 2)})
                prev_gray = g

    # Stamp timestamp banner & pack into 2 cols x 3 rows sheets (6 tiles/sheet)
    sample_im = Image.open(tiles[0]["path"])
    tw, th = sample_im.size
    sample_im.close()
    font = ImageFont.load_default()

    sheet_paths: list[Path] = []
    sheets_meta: list[dict[str, Any]] = []
    per_sheet = 6
    cols, rows = 2, 3
    pad = 8

    for s_idx in range(0, len(tiles), per_sheet):
        batch = tiles[s_idx : s_idx + per_sheet]
        sheet_num = (s_idx // per_sheet) + 1
        canvas_w = cols * tw + (cols + 1) * pad
        canvas_h = rows * th + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 22))
        tile_entries: list[dict[str, Any]] = []

        for local_i, tile in enumerate(batch):
            global_num = s_idx + local_i + 1
            r_idx = local_i // cols
            c_idx = local_i % cols
            x0 = pad + c_idx * (tw + pad)
            y0 = pad + r_idx * (th + pad)
            with Image.open(tile["path"]) as tim:
                tim_rgb = tim.convert("RGB")
                draw = ImageDraw.Draw(tim_rgb)
                label = f"#{global_num} {_fmt_ts_short(tile['start_sec'])} - {_fmt_ts_short(tile['end_sec'])}"
                bw = min(tw, len(label) * 7 + 16)
                draw.rectangle([0, 0, bw, 20], fill=(10, 12, 18))
                draw.text((6, 4), label, fill=(255, 235, 130), font=font)
                canvas.paste(tim_rgb, (x0, y0))
            tile_entries.append({"tile": global_num, "start_sec": tile["start_sec"], "end_sec": tile["end_sec"]})

        sp = sheets_dir / f"sheet_{sheet_num:02d}.jpg"
        canvas.save(sp, format="JPEG", quality=92)
        sheet_paths.append(sp)
        sheets_meta.append({"sheet": sp.name, "tiles": tile_entries})

    meta = {"fps": fps, "raw_frames": len(crop_files), "dedup_tiles": len(tiles), "sheets": sheets_meta}
    (sheets_dir / "sheets_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[COLLAGE] raw_frames={len(crop_files)} -> dedup_tiles={len(tiles)} -> sheets={len(sheet_paths)}", flush=True)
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


def analyze_collage_and_audio(
    gemini_key: str,
    vocals_wav: Path,
    sheet_paths: list[Path],
    work_dir: Path,
) -> tuple[dict[str, Any], str]:
    mp3_path = work_dir / "vocals_upload.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(mp3_path)],
        capture_output=True,
        check=True,
    )
    client = _gemini_client(gemini_key, timeout_ms=75_000)
    uploaded_audio = client.files.upload(file=str(mp3_path))
    try:
        for _ in range(20):
            state = getattr(getattr(uploaded_audio, "state", None), "name", None) or str(getattr(uploaded_audio, "state", ""))
            if state in ("ACTIVE", ""):
                break
            if state == "FAILED":
                raise RuntimeError("Gemini audio upload FAILED")
            time.sleep(1.0)
            uploaded_audio = client.files.get(name=uploaded_audio.name)

        image_parts = [types.Part.from_bytes(data=sp.read_bytes(), mime_type="image/jpeg") for sp in sheet_paths]
        prompt = (
            "You are an expert anime ADR scene director. You have TWO inputs:\n"
            "1) The isolated 45-second Japanese vocal stem (`vocals.wav`, 00:00.0 to 00:45.0) — PRIMARY source of truth for WHO is speaking, `gender` (`male|female|child|unknown`), `age_group`, `is_narrator`, and vocal timbre.\n"
            "2) High-res 2x3 timestamped subtitle-band collage sheet(s) (`sheet_01.jpg`, etc.) cropped from the bottom of the video.\n\n"
            "Rules:\n"
            "- Read any burned-in English subtitle text visible in the timestamped tiles (`subtitle_text_seen`). Stay faithful to what the subtitle says—do NOT invent extra words like 'lapdog' or 'hunter'!\n"
            "- If a tile has no burned-in English text (raw/clean scene), translate directly from the Japanese audio.\n"
            "- Listen to `vocals.wav` to assign speakers accurately (off-screen narrator vs antagonist vs bright female fairy/spirit vs young male hero). Keep the closing/ending cue on the correct male speaker unless a female voice clearly speaks it.\n"
            "- For each segment, provide `english_dub_text` (natural, fits `end_sec - start_sec`) AND `compact_alt_text` (25-35% shorter fallback).\n\n"
            "Return ONLY strict JSON:\n"
            "{\n"
            '  "scene_context": {"summary": "...", "genre_mood": "...", "relationships": "...", "proper_nouns": ["..."]},\n'
            '  "speakers": [{"speaker_id": "Speaker 0", "gender": "male|female|child|unknown", "age_group": "child|teen|young_adult|adult|elder", "is_narrator": true|false, "voice_description": "...", "suggested_tts_role": "narrator_male|narrator_female|adult_male|young_male|adult_female|young_female|child"}],\n'
            '  "segments": [{"start_sec": 0.0, "end_sec": 4.9, "speaker_id": "Speaker 0", "subtitle_text_seen": "...", "english_dub_text": "...", "compact_alt_text": "...", "emotion": "calm|excited|warm|serious"}]\n'
            "}"
        )

        contents = [uploaded_audio, *image_parts, prompt]
        last_err: Exception | None = None
        for model_name in GEMINI_MODELS:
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
                print(f"[GEMINI_COLLAGE] model={model_name} elapsed={el}s speakers={len(parsed.get('speakers', []))} segments={len(parsed.get('segments', []))}", flush=True)
                return parsed, model_name
            except Exception as exc:
                last_err = exc
                print(f"[GEMINI_COLLAGE] model={model_name} failed ({round(time.perf_counter()-t0, 2)}s): {type(exc).__name__}: {exc}", flush=True)
        raise RuntimeError(f"All Gemini models failed: {last_err}")
    finally:
        try:
            client.files.delete(name=uploaded_audio.name)
        except Exception:
            pass


def rewrite_shorter_line(gemini_key: str, subtitle_seen: str, current_en: str, slot_sec: float, raw_dur: float) -> str:
    client = _gemini_client(gemini_key, timeout_ms=30_000)
    target_words = max(2, int(round(slot_sec * 2.5)))
    prompt = (
        f"Tighten this English dubbing line so it speaks comfortably in {slot_sec:.2f}s (currently {raw_dur:.2f}s, ~{target_words} words max). "
        "Stay faithful to the meaning and proper nouns. Output ONLY the rewritten English line.\n"
        f"Subtitle/Ref: {subtitle_seen}\nCurrent English: {current_en}"
    )
    for model_name in GEMINI_MODELS[:2]:
        _pace_gemini(4.6)
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            txt = (getattr(resp, "text", None) or "").strip().strip('"').strip("'")
            if txt:
                return txt
        except Exception:
            continue
    return current_en


async def synth_nonempty_tts(deepgram_key: str, text: str, voice_id: str, page_num: int) -> bytes:
    """Hard non-empty TTS guard: retry up to 2 times (2s, 5s) and raise if < 1 KB."""
    for attempt in range(3):
        try:
            wav_bytes, _, _ = await asyncio.wait_for(
                deepgram_service.synthesize_deepgram_flux_detailed(
                    deepgram_key, text, voice_id=voice_id, speed=1.0, expressivity=0, page_number=page_num
                ),
                timeout=25.0,
            )
            if len(wav_bytes) >= 1024:
                return wav_bytes
            print(f"[TTS_WARN] seg {page_num} produced <1KB ({len(wav_bytes)}B), retrying...", flush=True)
        except Exception as exc:
            print(f"[TTS_WARN] seg {page_num} attempt {attempt+1} failed: {type(exc).__name__}", flush=True)
        if attempt < 2:
            await asyncio.sleep(2.0 if attempt == 0 else 5.0)
    raise RuntimeError(f"TTS failed non-empty guard for seg {page_num}: {text!r}")


async def main() -> None:
    t_start = time.perf_counter()
    src_video = REPO_ROOT / "output" / "milestone1_45s_test" / "source_45s.mp4"
    vocals_wav = REPO_ROOT / "output" / "debug_rebuild_45s" / "stems" / "vocals.wav"
    no_vocals_wav = REPO_ROOT / "output" / "debug_rebuild_45s" / "stems" / "no_vocals.wav"

    out_dir = REPO_ROOT / "output" / "gemini_collage_45s"
    sheets_dir = out_dir / "sheets"
    work_dir = out_dir / "work"
    segs_dir = work_dir / "segments"
    segs_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = out_dir / "final_dubbed_45s.mp4"

    db = SessionLocal()
    try:
        integ = db.query(UserIntegration).filter(UserIntegration.gemini_key_encrypted.isnot(None), UserIntegration.deepgram_key_encrypted.isnot(None)).first()
        gemini_key = decrypt_secret(integ.gemini_key_encrypted)
        deepgram_key = decrypt_secret(integ.deepgram_key_encrypted)
    finally:
        db.close()

    check_embedded_subtitles(src_video)
    sheet_paths, collage_meta = build_subtitle_collages(src_video, sheets_dir, work_dir)
    parsed, model_used = analyze_collage_and_audio(gemini_key, vocals_wav, sheet_paths, work_dir)
    (out_dir / "gemini_collage_analysis.json").write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")

    used_voices: set[str] = set()
    speakers = parsed.get("speakers") or []
    speaker_voice_map: dict[str, str] = {}
    speaker_gender_map: dict[str, str] = {}
    for spk in speakers:
        sid = str(spk.get("speaker_id") or "Speaker 0")
        vid = auto_assign_distinct_voice(spk, used_voices)
        spk["voice_id"] = vid
        speaker_voice_map[sid] = vid
        speaker_gender_map[sid] = str(spk.get("gender") or "male").lower()

    raw_segments = sorted(parsed.get("segments") or [], key=lambda s: float(s.get("start_sec", 0.0)))
    segments: list[dict[str, Any]] = []
    for seg in raw_segments:
        st = max(0.0, float(seg.get("start_sec", 0.0)))
        en = max(st + 0.25, float(seg.get("end_sec", st + 0.8)))
        txt_en = str(seg.get("english_dub_text") or "").strip()
        if not txt_en:
            continue
        sid = str(seg.get("speaker_id") or "Speaker 0")
        segments.append(
            {
                "index": len(segments),
                "start": round(st, 3),
                "end": round(en, 3),
                "slot_sec": round(en - st, 2),
                "speaker_id": sid,
                "voice_id": speaker_voice_map.get(sid, "flux-cliff-en"),
                "subtitle_text_seen": str(seg.get("subtitle_text_seen") or "").strip(),
                "english_dub_text": txt_en,
                "compact_alt_text": str(seg.get("compact_alt_text") or "").strip(),
                "emotion": str(seg.get("emotion") or "neutral"),
            }
        )
    for i in range(len(segments) - 1):
        if segments[i]["end"] > segments[i + 1]["start"] - 0.02:
            segments[i]["end"] = round(max(segments[i]["start"] + 0.20, segments[i + 1]["start"] - 0.02), 3)
            segments[i]["slot_sec"] = round(segments[i]["end"] - segments[i]["start"], 2)

    # Ending speaker continuity guard
    if len(segments) >= 2:
        last, prev = segments[-1], segments[-2]
        last_g = speaker_gender_map.get(last["speaker_id"], "male")
        prev_g = speaker_gender_map.get(prev["speaker_id"], "male")
        low_txt = f"{last['english_dub_text']} {last['subtitle_text_seen']}".lower()
        if last_g in ("female", "child") and prev_g == "male" and (last["end"] - last["start"]) <= 2.0 and not any(t in low_txt for t in FEMALE_REACTION_TOKENS):
            last["speaker_id"] = prev["speaker_id"]
            last["voice_id"] = prev["voice_id"]

    orig_rms_dbs, clip_ref_db = dubbing_service.compute_segment_orig_rms_db(vocals_wav, segments)

    # 2-pass TTS + measure-then-tighten
    seg_wav_paths: list[Path] = [segs_dir / f"seg_{i:04d}.wav" for i in range(len(segments))]
    sem = asyncio.Semaphore(2)
    timing_audit: list[dict[str, Any]] = [{} for _ in range(len(segments))]

    async def process_seg(idx: int) -> None:
        async with sem:
            seg = segments[idx]
            slot_sec = float(seg["slot_sec"])
            wav_bytes = await synth_nonempty_tts(deepgram_key, seg["english_dub_text"], seg["voice_id"], idx + 1)
            raw_dur = _trimmed_wav_dur(wav_bytes)
            rewritten = "no"
            final_text = seg["english_dub_text"]
            if raw_dur > slot_sec * 1.15:
                alt = seg["compact_alt_text"]
                if alt and len(alt) < len(final_text):
                    alt_bytes = await synth_nonempty_tts(deepgram_key, alt, seg["voice_id"], idx + 1)
                    alt_dur = _trimmed_wav_dur(alt_bytes)
                    if alt_dur < raw_dur:
                        wav_bytes, raw_dur, final_text, rewritten = alt_bytes, alt_dur, alt, "compact_alt"
                if raw_dur > slot_sec * 1.15:
                    tight = await asyncio.to_thread(rewrite_shorter_line, gemini_key, seg["subtitle_text_seen"], final_text, slot_sec, raw_dur)
                    if tight and tight != final_text:
                        t_bytes = await synth_nonempty_tts(deepgram_key, tight, seg["voice_id"], idx + 1)
                        t_dur = _trimmed_wav_dur(t_bytes)
                        if t_dur < raw_dur:
                            wav_bytes, raw_dur, final_text, rewritten = t_bytes, t_dur, tight, "gemini_rewrite"
            seg_wav_paths[idx].write_bytes(wav_bytes)
            seg["final_text"] = final_text
            timing_audit[idx] = {
                "index": idx,
                "time": f"{seg['start']:.2f}-{seg['end']:.2f}s",
                "slot_sec": slot_sec,
                "raw_tts_dur": raw_dur,
                "rewritten": rewritten,
                "final_text": final_text,
            }

    await asyncio.gather(*(process_seg(i) for i in range(len(segments))))

    seg_items = [
        {"wav_path": str(seg_wav_paths[i]), "start_sec": segments[i]["start"], "end_sec": segments[i]["end"], "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None}
        for i in range(len(segments))
    ]
    final_dur = dubbing_service.build_final_dubbed_video(
        src_video, seg_items, final_mp4, work_dir, bg_volume=0.8, has_source_audio=True, clip_ref_db=clip_ref_db, no_vocals_wav=no_vocals_wav
    )

    for i in range(len(segments)):
        fp = work_dir / f"fitted_{i:04d}.wav"
        f_dur = 0.0
        if fp.is_file():
            with wave.open(str(fp), "rb") as wf:
                f_dur = round(wf.getnframes() / float(wf.getframerate()), 3)
        timing_audit[i]["final_dur"] = f_dur
        timing_audit[i]["tempo"] = round(min(1.15, max(0.90, float(seg_items[i].get("atempo", 1.0)))), 3)

    srt_lines = []
    for i, s in enumerate(segments, start=1):
        fd = timing_audit[i - 1]["final_dur"] or s["slot_sec"]
        srt_lines.extend([str(i), f"{_fmt_srt_ts(s['start'])} --> {_fmt_srt_ts(min(s['end'] + 0.25, s['start'] + fd))}", s["final_text"], ""])
    (out_dir / "english_dub.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    md_lines = [
        "# Gemini Collage OCR + Audio Stem Experiment — 45s",
        "",
        f"- Model: `{model_used}` | Dedup tiles: `{collage_meta['dedup_tiles']}` | Sheets: `{len(sheet_paths)}` | Duration: `{final_dur:.3f}s`",
        "",
        "## Detected Speakers",
        "",
        "| Speaker | Gender | Age Group | Narrator | Role | Voice ID | Description |",
        "|---|---|---|---|---|---|---|",
    ]
    for spk in speakers:
        md_lines.append(
            f"| {spk.get('speaker_id')} | {spk.get('gender')} | {spk.get('age_group')} | {spk.get('is_narrator')} | {spk.get('suggested_tts_role')} | {spk.get('voice_id')} | {str(spk.get('voice_description') or '').replace('|', '/')} |"
        )
    md_lines.extend(["", "## Segments", "", "| # | Time | Speaker | Voice | Tempo | Subtitle Seen | Adapted EN |", "|---|---|---|---|---|---|---|"])
    for i, s in enumerate(segments):
        md_lines.append(
            f"| {i} | {s['start']:.2f}-{s['end']:.2f}s | {s['speaker_id']} | {s['voice_id']} | {timing_audit[i]['tempo']} | {s['subtitle_text_seen'].replace('|', '/')} | {s['final_text'].replace('|', '/')} |"
        )
    (out_dir / "transcript_and_dub.md").write_text("\n".join(md_lines), encoding="utf-8")
    total_elapsed = round(time.perf_counter() - t_start, 2)
    (out_dir / "metrics.json").write_text(
        json.dumps({"model_used": model_used, "total_sec": total_elapsed, "peak_ram_mb": rss_mb(), "collage_meta": collage_meta, "timing_audit": timing_audit}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"COLLAGE_EXP_OK final_dur={final_dur:.3f}s total={total_elapsed}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
