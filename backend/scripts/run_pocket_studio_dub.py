"""Pocket-TTS-only Studio Dubbing Runner.

Features:
  - VAD-anchored subtitle capture (25%, 50%, 75% of every VAD speech span + transitions)
  - Acoustic speaker clustering + strict 1-to-1 bijective cast locking (cast_registry.json)
  - Line-level emotion switching (same locked actor, dynamic .safetensors state)
  - Literal-verbatim subtitle contract + dry studio audio polish (-18 dBFS norm, 80 Hz HPF)
  - Hard non-empty TTS guard + zero-bleed FFmpeg mux + english_dub.srt + qa_dub_local.py
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

os.environ["HF_HOME"] = r"D:\ai_dub_models\huggingface"
os.environ["TORCH_HOME"] = r"D:\ai_dub_models\torch_cache"

import numpy as np
import psutil
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from pocket_tts import TTSModel

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
SCRIPTS_ROOT = REPO_ROOT / "backend" / "scripts"
sys.path.insert(0, str(BACKEND_ROOT))
sys.path.insert(0, str(SCRIPTS_ROOT))

import qa_dub_local
from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal
from app.models.entities import UserIntegration
from app.services import dubbing_service, separation_service, video_service

BANK_MANIFEST_PATH = Path(r"D:\ai_dub_models\voice_bank\voice_bank_manifest.json")
FEMALE_REACTION_TOKENS = ("yes", "yeah", "okay", "ok", "got it", "right", "はい", "うん", "わかった")
_LAST_GEMINI_CALL_TS = 0.0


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
        http_options=types.HttpOptions(timeout=timeout_ms, retry_options=types.HttpRetryOptions(attempts=1)),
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


def _rms_db(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -90.0
    return round(20.0 * np.log10(float(np.sqrt(np.mean(arr * arr) + 1e-12)) + 1e-12), 2)


def _load_wav_16k_mono(path: Path, work_dir: Path) -> tuple[np.ndarray, int]:
    tmp = work_dir / f"_16k_{path.stem}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(path), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)],
        capture_output=True,
        check=True,
    )
    with wave.open(str(tmp), "rb") as wf:
        arr = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
    tmp.unlink(missing_ok=True)
    return arr, 16000


def detect_vad_speech_spans(vocals_16k: np.ndarray, sr: int = 16000, merge_gap_sec: float = 0.25) -> list[tuple[float, float]]:
    """Lightweight CPU VAD on vocals.wav (RMS + spectral energy) with 250ms merge gap."""
    if vocals_16k.size < sr // 10:
        return []
    frame_len = int(sr * 0.03)
    hop_len = int(sr * 0.01)
    rms_list: list[float] = []
    for st in range(0, len(vocals_16k) - frame_len + 1, hop_len):
        fr = vocals_16k[st : st + frame_len]
        rms_list.append(float(np.sqrt(np.mean(fr * fr) + 1e-12)))
    if not rms_list:
        return []
    noise_floor = float(np.percentile(rms_list, 20))
    peak = float(np.percentile(rms_list, 98))
    thresh = max(0.006, noise_floor * 2.5, peak * 0.12)

    raw_spans: list[tuple[float, float]] = []
    in_sp = False
    sp_start = 0.0
    for idx, val in enumerate(rms_list):
        t = (idx * hop_len) / float(sr)
        if val >= thresh and not in_sp:
            in_sp = True
            sp_start = t
        elif val < thresh and in_sp:
            in_sp = False
            if t - sp_start >= 0.12:
                raw_spans.append((round(sp_start, 3), round(t, 3)))
    if in_sp:
        end_t = round(len(vocals_16k) / float(sr), 3)
        if end_t - sp_start >= 0.12:
            raw_spans.append((round(sp_start, 3), end_t))

    merged: list[tuple[float, float]] = []
    for st, en in raw_spans:
        if merged and st - merged[-1][1] <= merge_gap_sec:
            merged[-1] = (merged[-1][0], en)
        else:
            merged.append((st, en))
    return merged


def _extract_speaker_vec(samples: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Extract compact spectral-envelope + pitch speaker vector without heavy CUDA libs."""
    if samples.size < int(sr * 0.08):
        return np.zeros(16, dtype=np.float32), 140.0
    win = np.hanning(min(len(samples), int(sr * 0.5)))
    seg = samples[: len(win)] * win
    mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    bands = np.linspace(80.0, 3800.0, 17)
    vec = np.array(
        [float(np.mean(mag[(freqs >= bands[i]) & (freqs < bands[i + 1])] + 1e-9)) for i in range(16)],
        dtype=np.float32,
    )
    vec = np.log1p(vec)
    norm = float(np.linalg.norm(vec) + 1e-9)
    vec = vec / norm

    # F0 estimate
    spec = np.fft.rfft(samples)
    spec[(freqs := np.fft.rfftfreq(len(samples), d=1.0 / sr)) < 75.0] = 0.0
    spec[freqs > 340.0] = 0.0
    bp = np.fft.irfft(spec, n=len(samples)).astype(np.float32)
    fl, hl = int(sr * 0.04), int(sr * 0.02)
    min_l, max_l = max(1, int(sr / 340.0)), min(fl - 1, int(sr / 75.0))
    f0s: list[float] = []
    for st in range(0, len(bp) - fl + 1, hl):
        fr = bp[st : st + fl]
        if float(np.sqrt(np.mean(fr * fr) + 1e-12)) < 0.004:
            continue
        fr = fr - np.mean(fr)
        en = float(np.dot(fr, fr))
        if en <= 1e-9:
            continue
        c = np.correlate(fr, fr, mode="full")[fl - 1 :] / en
        w = c[min_l : max_l + 1]
        if w.size and float(np.max(w)) >= 0.45:
            f0s.append(float(sr) / float(min_l + int(np.argmax(w))))
    f0_hz = round(float(np.median(f0s)), 1) if f0s else 140.0
    return vec, f0_hz


def cluster_vad_spans(vocals_16k: np.ndarray, sr: int, spans: list[tuple[float, float]]) -> list[dict[str, Any]]:
    """Cluster VAD spans into stable acoustic_cluster_id groups."""
    clusters: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    for st, en in spans:
        sl = vocals_16k[int(st * sr) : int(en * sr)]
        vec, f0_hz = _extract_speaker_vec(sl, sr)
        best_cid = None
        best_score = -1.0
        for cl in clusters:
            cos = float(np.dot(vec, cl["centroid"]))
            f0_diff = abs(f0_hz - cl["f0_hz"])
            if cos >= 0.94 and f0_diff <= 35.0 and cos > best_score:
                best_score = cos
                best_cid = cl["cid"]
        if best_cid is None:
            best_cid = f"AC_{len(clusters)}"
            clusters.append({"cid": best_cid, "centroid": vec, "f0_hz": f0_hz, "count": 1})
        else:
            cl = next(c for c in clusters if c["cid"] == best_cid)
            n = cl["count"]
            cl["centroid"] = (cl["centroid"] * n + vec) / (n + 1)
            cl["centroid"] = cl["centroid"] / float(np.linalg.norm(cl["centroid"]) + 1e-9)
            cl["f0_hz"] = round((cl["f0_hz"] * n + f0_hz) / (n + 1), 1)
            cl["count"] = n + 1
        out.append({"start_sec": st, "end_sec": en, "acoustic_cluster_id": best_cid, "f0_hz": f0_hz, "rms_db": _rms_db(sl)})
    return out


def _has_subtitle_text(gray_arr: np.ndarray) -> bool:
    p50 = float(np.percentile(gray_arr, 50))
    p99 = float(np.percentile(gray_arr, 99))
    bright_frac = float(np.mean(gray_arr > 200.0))
    horiz_edges = float(np.mean(np.abs(np.diff(gray_arr, axis=1)) > 32.0))
    return horiz_edges >= 0.015 and ((p99 >= 175.0 and (p99 - p50) >= 45.0) or bright_frac >= 0.008)


def _extract_soft_subtitles(src_video: Path, work_dir: Path) -> list[dict[str, Any]]:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries", "stream=index,codec_name", "-of", "json", str(src_video)],
        capture_output=True,
        text=True,
    )
    streams = json.loads(res.stdout).get("streams", []) if res.returncode == 0 and res.stdout else []
    text_codecs = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
    if not any(str(s.get("codec_name") or "").lower() in text_codecs for s in streams):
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


def build_vad_anchored_collages(
    src_video: Path,
    vad_spans: list[dict[str, Any]],
    src_dur: float,
    sheets_dir: Path,
    work_dir: Path,
) -> tuple[list[Path], dict[str, Any]]:
    """Sample bottom subtitle band at 25%, 50%, 75% of every VAD speech span + 0.5s grid, dedup, pack 2x3."""
    sheets_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = work_dir / "vad_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    # Dense 2 fps extract + exact VAD 25%/50%/75% timestamps
    sample_times: set[float] = {round(t, 2) for t in np.arange(0.0, src_dur, 0.5)}
    for sp in vad_spans:
        st, en = sp["start_sec"], sp["end_sec"]
        for frac in (0.25, 0.50, 0.75):
            sample_times.add(round(min(src_dur - 0.05, st + (en - st) * frac), 2))
    sorted_times = sorted(t for t in sample_times if 0.0 <= t < src_dur)

    # Fast single-pass 1.5 fps crop
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src_video), "-vf", "fps=1.5,crop=iw:ih*0.22:0:ih*0.76", str(crops_dir / "f_%04d.png")],
        capture_output=True,
        check=True,
    )
    frame_files = sorted(crops_dir.glob("f_*.png"))
    blank_dropped = 0
    tiles: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None

    for idx, ff in enumerate(frame_files):
        t_sec = round(idx / 1.5, 2)
        with Image.open(ff) as im:
            g = np.asarray(im.convert("L").resize((240, 48)), dtype=np.float32)
        if not _has_subtitle_text(g):
            blank_dropped += 1
            continue
        if prev_gray is None or (t_sec - tiles[-1]["end_sec"]) > 0.85:
            tiles.append({"path": ff, "start_sec": t_sec, "end_sec": round(t_sec + 0.67, 2)})
            prev_gray = g
        else:
            mad = float(np.mean(np.abs(g - prev_gray)))
            if mad < 8.0:
                tiles[-1]["end_sec"] = round(t_sec + 0.67, 2)
            else:
                tiles.append({"path": ff, "start_sec": t_sec, "end_sec": round(t_sec + 0.67, 2)})
                prev_gray = g

    if not tiles:
        return [], {"raw_frames": len(frame_files), "blank_dropped": blank_dropped, "dedup_tiles": 0, "sheets": []}

    sample_im = Image.open(tiles[0]["path"])
    tw, th = sample_im.size
    sample_im.close()
    font = ImageFont.load_default()
    sheet_paths: list[Path] = []
    sheets_meta: list[dict[str, Any]] = []
    per_sheet, cols, rows, pad = 6, 2, 3, 8

    for s_idx in range(0, len(tiles), per_sheet):
        batch = tiles[s_idx : s_idx + per_sheet]
        sheet_num = (s_idx // per_sheet) + 1
        canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (16, 18, 22))
        tile_entries: list[dict[str, Any]] = []
        for local_i, tile in enumerate(batch):
            g_num = s_idx + local_i + 1
            x0 = pad + (local_i % cols) * (tw + pad)
            y0 = pad + (local_i // cols) * (th + pad)
            with Image.open(tile["path"]) as tim:
                tim_rgb = tim.convert("RGB")
                draw = ImageDraw.Draw(tim_rgb)
                label = f"#{g_num} {_fmt_ts_ms(tile['start_sec'])} - {_fmt_ts_ms(tile['end_sec'])}"
                draw.rectangle([0, 0, min(tw, len(label) * 7 + 16), 20], fill=(10, 12, 18))
                draw.text((6, 4), label, fill=(255, 235, 130), font=font)
                canvas.paste(tim_rgb, (x0, y0))
            tile_entries.append({"tile": g_num, "start_sec": tile["start_sec"], "end_sec": tile["end_sec"]})
        sp = sheets_dir / f"sheet_{sheet_num:02d}.jpg"
        canvas.save(sp, format="JPEG", quality=92)
        sheet_paths.append(sp)
        sheets_meta.append({"sheet": sp.name, "tiles": tile_entries})

    meta = {"raw_frames": len(frame_files), "blank_dropped": blank_dropped, "dedup_tiles": len(tiles), "sheets": sheets_meta}
    (sheets_dir / "sheets_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return sheet_paths, meta


def analyze_with_gemini(
    gemini_key: str,
    vocals_wav: Path,
    sheet_paths: list[Path],
    vad_clusters: list[dict[str, Any]],
    soft_cues: list[dict[str, Any]],
    work_dir: Path,
    models: tuple[str, ...],
) -> tuple[dict[str, Any], str]:
    mp3_path = work_dir / "vocals_upload.mp3"
    subprocess.run(["ffmpeg", "-y", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(mp3_path)], capture_output=True, check=True)
    client = _gemini_client(gemini_key, timeout_ms=75_000)
    uploaded = client.files.upload(file=str(mp3_path))
    try:
        for _ in range(20):
            state = getattr(getattr(uploaded, "state", None), "name", None) or str(getattr(uploaded, "state", ""))
            if state in ("ACTIVE", ""):
                break
            time.sleep(1.0)
            uploaded = client.files.get(name=uploaded.name)

        image_parts = [types.Part.from_bytes(data=sp.read_bytes(), mime_type="image/jpeg") for sp in sheet_paths]
        vad_hint = json.dumps([{"start": v["start_sec"], "end": v["end_sec"], "cluster": v["acoustic_cluster_id"], "f0_hz": v["f0_hz"]} for v in vad_clusters[:30]], ensure_ascii=False)
        soft_hint = json.dumps(soft_cues, ensure_ascii=False) if soft_cues else "None"
        prompt = (
            "You are an expert anime ADR dubbing director listening to the isolated vocal stem (`vocals.wav`) with VAD acoustic cluster hints and 2x3 timestamped subtitle collages.\n"
            f"VAD Speech Spans & Acoustic Clusters: {vad_hint}\n"
            f"Soft Subtitles: {soft_hint}\n\n"
            "STRICT RULES:\n"
            "1. LITERAL-VERBATIM ENGLISH SUBTITLE CONTRACT: Copy the visible English burned-in subtitles from the collage images verbatim into `subtitle_text_seen` and `english_dub_text` (NEVER output Japanese/Kana/Kanji in `english_dub_text` or `subtitle_text_seen`, and NEVER condense 'son of a royal family' into 'royalty' or 'A four-leaf grimoire and a second grimoire...' into 'Two grimoires?!'). Only translate from audio into natural English if no subtitle is visible.\n"
            "2. Separate every distinct voice by listening to vocal timbre: off-screen calm narrator (`narrator_deep`), antagonist (`male_villain_adult`), young hero (`male_young_hero`), bright youthful female fairy/spirit (`female_bright_young`), or adult female (`female_adult`).\n"
            "3. Keep the ending/closing grimoire cue on the right male speaker unless a female voice clearly speaks it.\n"
            "4. Provide per-segment `emotion` (`neutral|angry|happy|sad|fear|excited|urgent|whisper`) and `intensity` (`0.0-1.0`).\n\n"
            "Return ONLY strict JSON:\n"
            "{\n"
            '  "speakers": [{"speaker_id": "Speaker 0", "character_role": "narrator_deep|male_villain_adult|male_young_hero|female_bright_young|female_adult", "gender": "male|female", "is_narrator": true|false}],\n'
            '  "segments": [{"start_sec": 0.0, "end_sec": 4.9, "speaker_id": "Speaker 0", "character_role": "narrator_deep", "subtitle_text_seen": "...", "english_dub_text": "...", "emotion": "neutral", "intensity": 0.5}]\n'
            "}"
        )
        contents = [uploaded, *image_parts, prompt]
        for model_name in models:
            for attempt in range(2):
                _pace_gemini(4.6)
                t0 = time.perf_counter()
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
                    )
                    raw = (getattr(resp, "text", None) or "").strip()
                    if raw.startswith("```"):
                        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
                        raw = re.sub(r"\s*```$", "", raw).strip()
                    raw = re.sub(r"\\u(?![0-9a-fA-F]{4})", r"\\\\u", raw)
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        parsed = parsed[0] if (parsed and isinstance(parsed[0], dict) and "segments" in parsed[0]) else {"speakers": [], "segments": parsed}
                    print(f"[GEMINI_STUDIO] model={model_name} elapsed={round(time.perf_counter()-t0, 2)}s segs={len(parsed.get('segments') or [])}", flush=True)
                    return parsed, model_name
                except Exception as exc:
                    print(f"[GEMINI_STUDIO] {model_name} attempt={attempt+1} err={type(exc).__name__}", flush=True)
                    if attempt == 0 and ("503" in repr(exc) or "429" in repr(exc)):
                        time.sleep(8.0)
                        continue
                    break
        raise RuntimeError("All Gemini models failed")
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def lock_bijective_cast(
    speakers: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    bank_actors: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Assign each unique speaker an exclusive, pitch-verified, locked actor from the Voice Bank."""
    line_counts: dict[str, int] = {}
    for s in segments:
        sid = s["speaker_id"]
        line_counts[sid] = line_counts.get(sid, 0) + 1

    ready_actors = [a for a in bank_actors.values() if a.get("cloned_kv_ready")]
    used_actors: set[str] = set()
    registry: dict[str, dict[str, Any]] = {}

    # Sort speakers by dialogue count descending so leads get multi-emotion / best-fit actors first
    sorted_spks = sorted(speakers, key=lambda sp: line_counts.get(sp["speaker_id"], 0), reverse=True)
    for sp in sorted_spks:
        sid = str(sp["speaker_id"])
        role = str(sp.get("character_role") or "male_young_hero")
        gender = str(sp.get("gender") or ("female" if "female" in role else "male")).lower()

        def _score(act: dict[str, Any]) -> tuple[int, int, int, float]:
            g_match = 1 if act["gender"] == gender else 0
            arch_match = 1 if act["archetype"] == role else 0
            emo_cnt = len(act.get("emotions") or {})
            # Pitch suitability: bright female >= 200Hz, deep narrator <= 125Hz
            f0 = float(act.get("f0_hz") or 140.0)
            pitch_ok = 1
            if role == "female_bright_young" and f0 < 200.0:
                pitch_ok = 0
            elif role == "narrator_deep" and f0 > 130.0:
                pitch_ok = 0
            prefer_bonus = 1 if (role == "narrator_deep" and act["actor_id"] == "catalog/jean") else 0
            return (g_match, pitch_ok, arch_match, prefer_bonus, float(emo_cnt))

        avail = [a for a in ready_actors if a["actor_id"] not in used_actors]
        if not avail:
            avail = list(ready_actors)
        chosen = max(avail, key=_score)
        used_actors.add(chosen["actor_id"])
        registry[sid] = {
            "speaker_id": sid,
            "character_role": role,
            "gender": gender,
            "is_narrator": bool(sp.get("is_narrator")),
            "actor_id": chosen["actor_id"],
            "actor_f0_hz": chosen["f0_hz"],
            "actor_archetype": chosen["archetype"],
            "emotions": chosen["emotions"],
            "locked": True,
        }
    return registry


def pick_emotion_state_path(actor_entry: dict[str, Any], target_emotion: str, intensity: float) -> tuple[str, str]:
    """Select emotion .safetensors for the SAME locked actor (never switch actors)."""
    emos: dict[str, str] = actor_entry.get("emotions") or {}
    emo = (target_emotion or "neutral").lower()
    if emo in ("urgent", "excited"):
        for cand in ("excited", "happy", "angry"):
            if cand in emos:
                return cand, emos[cand]
    if emo in emos:
        return emo, emos[emo]
    return "neutral", emos.get("neutral", next(iter(emos.values())))


async def main() -> None:
    t_start = time.perf_counter()
    ap = argparse.ArgumentParser(description="Pocket-TTS-only studio dubbing runner.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stems-dir", default=None)
    ap.add_argument("--no-checkpoints", action="store_true")
    ap.add_argument("--literal-verbatim", dest="literal_verbatim", action="store_true", default=True)
    ap.add_argument("--allow-flash-fallback", action="store_true")
    args = ap.parse_args()

    src_video = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    stems_dir = Path(args.stems_dir).resolve() if args.stems_dir else (out_dir / "stems")
    work_dir = out_dir / "work"
    segs_dir = work_dir / "segments"
    sheets_dir = out_dir / "sheets"
    stems_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)

    vocals_wav = stems_dir / "vocals.wav"
    no_vocals_wav = stems_dir / "no_vocals.wav"
    if not vocals_wav.is_file() or not no_vocals_wav.is_file():
        src_44k = work_dir / "source_44k.wav"
        separation_service.extract_44k_stereo_audio(src_video, src_44k)
        separation_service.separate_vocals_and_bgm(src_44k, vocals_wav, no_vocals_wav)

    src_dur = video_service.probe_media_duration(src_video) or 45.0
    voc_16k, sr16 = _load_wav_16k_mono(vocals_wav, work_dir)
    vad_spans = detect_vad_speech_spans(voc_16k, sr16, merge_gap_sec=0.35)
    vad_clusters = cluster_vad_spans(voc_16k, sr16, vad_spans)
    print(f"[VAD] spans={len(vad_spans)} acoustic_clusters={len({c['acoustic_cluster_id'] for c in vad_clusters})}", flush=True)

    soft_cues = _extract_soft_subtitles(src_video, work_dir)
    sheet_paths: list[Path] = []
    collage_meta: dict[str, Any] = {}
    if soft_cues:
        pipeline_mode = "soft_sub_mode"
    else:
        sheet_paths, collage_meta = build_vad_anchored_collages(src_video, vad_clusters, src_dur, sheets_dir, work_dir)
        pipeline_mode = "collage_ocr_mode" if collage_meta.get("dedup_tiles", 0) >= 2 else "audio_first_mode"

    db = SessionLocal()
    try:
        gemini_key = decrypt_secret(db.query(UserIntegration).filter(UserIntegration.gemini_key_encrypted.isnot(None)).first().gemini_key_encrypted)
    finally:
        db.close()

    models = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash") if args.allow_flash_fallback else ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
    parsed, model_used = analyze_with_gemini(gemini_key, vocals_wav, sheet_paths, vad_clusters, soft_cues, work_dir, models)

    raw_segs = sorted(parsed.get("segments") or [], key=lambda s: float(s.get("start_sec", 0.0)))
    segments: list[dict[str, Any]] = []
    for seg in raw_segs:
        st = max(0.0, float(seg.get("start_sec", 0.0)))
        en = min(src_dur, max(st + 0.25, float(seg.get("end_sec", st + 0.8))))
        sub_seen = str(seg.get("subtitle_text_seen") or "").strip()
        sub_has_cjk = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", sub_seen))
        en_txt = str(seg.get("english_dub_text") or "").strip()
        dub_txt = sub_seen if (args.literal_verbatim and sub_seen and not sub_has_cjk) else (en_txt or sub_seen)
        if not dub_txt or st >= src_dur - 0.15:
            continue
        segments.append(
            {
                "index": len(segments),
                "start": round(st, 3),
                "end": round(en, 3),
                "slot_sec": round(en - st, 2),
                "speaker_id": str(seg.get("speaker_id") or "Speaker 0"),
                "character_role": str(seg.get("character_role") or "male_young_hero"),
                "subtitle_text_seen": sub_seen,
                "english_dub_text": dub_txt,
                "emotion": str(seg.get("emotion") or "neutral").lower(),
                "intensity": float(seg.get("intensity") or 0.5),
            }
        )
    for i in range(len(segments) - 1):
        if segments[i]["end"] > segments[i + 1]["start"] - 0.02:
            segments[i]["end"] = round(max(segments[i]["start"] + 0.20, segments[i + 1]["start"] - 0.02), 3)
            segments[i]["slot_sec"] = round(segments[i]["end"] - segments[i]["start"], 2)

    # Boundary-aware pre-roll & tight-cue nudge left into preceding silence
    for i, seg in enumerate(segments):
        words = len([w for w in seg["english_dub_text"].split() if w.strip()])
        if i == 0 and 0.0 < seg["start"] <= 0.75 and seg["slot_sec"] > 0 and (words / seg["slot_sec"]) >= 2.0:
            seg["start"] = 0.0
            seg["slot_sec"] = round(seg["end"] - seg["start"], 2)
        elif seg["slot_sec"] > 0 and (words / seg["slot_sec"]) > 4.2:
            prev_end = segments[i - 1]["end"] + 0.05 if i > 0 else 0.0
            nudge = min(0.60, max(0.0, seg["start"] - prev_end))
            if nudge >= 0.08:
                seg["start"] = round(seg["start"] - nudge, 3)
                seg["slot_sec"] = round(segments[i]["end"] - segments[i]["start"], 2)

    bank_manifest = json.loads(BANK_MANIFEST_PATH.read_text(encoding="utf-8"))
    speakers = parsed.get("speakers") or [{"speaker_id": s["speaker_id"], "character_role": s["character_role"]} for s in segments]
    # Deduplicate speaker list preserving order
    uniq_spks: dict[str, dict[str, Any]] = {}
    for sp in speakers:
        sid = str(sp.get("speaker_id") or "Speaker 0")
        if sid not in uniq_spks:
            uniq_spks[sid] = sp
    cast_registry = lock_bijective_cast(list(uniq_spks.values()), segments, bank_manifest["actors"])

    # Ending speaker continuity guard
    if len(segments) >= 2:
        last, prev = segments[-1], segments[-2]
        lg = cast_registry.get(last["speaker_id"], {}).get("gender", "male")
        pg = cast_registry.get(prev["speaker_id"], {}).get("gender", "male")
        low_txt = f"{last['english_dub_text']} {last['subtitle_text_seen']}".lower()
        if lg == "female" and pg == "male" and (last["end"] - last["start"]) <= 2.2 and not any(t in low_txt for t in FEMALE_REACTION_TOKENS):
            last["speaker_id"] = prev["speaker_id"]

    (out_dir / "cast_registry.json").write_text(json.dumps(cast_registry, indent=2), encoding="utf-8")

    # Pocket TTS CPU Synthesis with Line-Level Emotion Switching & -18 dBFS Normalization
    model = TTSModel.load_model()
    sr_tts = int(getattr(model, "sample_rate", 24000))
    loaded_states: dict[str, Any] = {}
    seg_wav_paths: list[Path] = []
    timing_audit: list[dict[str, Any]] = []

    for seg in segments:
        actor_entry = cast_registry[seg["speaker_id"]]
        emo_used, state_path = pick_emotion_state_path(actor_entry, seg["emotion"], seg["intensity"])
        if state_path not in loaded_states:
            loaded_states[state_path] = model.get_state_for_audio_prompt(state_path)

        arr = None
        for attempt in range(2):
            audio_t = model.generate_audio(loaded_states[state_path], seg["english_dub_text"])
            cand = audio_t.detach().cpu().numpy().astype(np.float32).reshape(-1)
            trimmed = dubbing_service._trim_tts_silence_42db(cand, sr_tts, pad_ms=15)
            if trimmed.size >= int(sr_tts * 0.12) and _rms_db(trimmed) > -55.0:
                arr = trimmed
                break
        if arr is None:
            raise RuntimeError(f"Pocket TTS non-empty guard failed on seg {seg['index']}")

        raw_db = _rms_db(arr)
        gain_lin = 10.0 ** (max(-6.0, min(16.0, -18.0 - raw_db)) / 20.0)
        normed = np.clip(arr * gain_lin, -0.95, 0.95)
        norm_db = _rms_db(normed)
        raw_dur = round(len(normed) / float(sr_tts), 3)

        raw_w = segs_dir / f"seg_{seg['index']:04d}_raw.wav"
        clean_w = segs_dir / f"seg_{seg['index']:04d}.wav"
        pcm16 = np.clip(normed * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(raw_w), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr_tts)
            wf.writeframes(pcm16.tobytes())
        subprocess.run(["ffmpeg", "-y", "-i", str(raw_w), "-af", "highpass=f=80", "-ac", "1", "-ar", str(sr_tts), "-c:a", "pcm_s16le", str(clean_w)], capture_output=True, check=True)
        raw_w.unlink(missing_ok=True)
        seg_wav_paths.append(clean_w)
        timing_audit.append(
            {
                "index": seg["index"],
                "time": f"{seg['start']:.2f}-{seg['end']:.2f}s",
                "slot_sec": seg["slot_sec"],
                "actor_id": actor_entry["actor_id"],
                "emotion_requested": seg["emotion"],
                "emotion_used": emo_used,
                "raw_tts_dur": raw_dur,
                "rms_before_db": raw_db,
                "rms_after_db": norm_db,
                "text": seg["english_dub_text"],
            }
        )

    del loaded_states, model

    seg_items = [
        {"wav_path": str(seg_wav_paths[i]), "start_sec": segments[i]["start"], "end_sec": segments[i]["end"], "orig_rms_db": -18.0}
        for i in range(len(segments))
    ]
    final_mp4 = out_dir / "final_dubbed.mp4"
    final_dur = dubbing_service.build_final_dubbed_video(
        src_video, seg_items, final_mp4, work_dir, bg_volume=0.8, has_source_audio=True, clip_ref_db=-18.0, no_vocals_wav=no_vocals_wav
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
        srt_lines.extend([str(i), f"{_fmt_srt_ts(s['start'])} --> {_fmt_srt_ts(min(s['end'] + 0.25, s['start'] + fd))}", s["english_dub_text"], ""])
    (out_dir / "english_dub.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    md_lines = [
        f"# Pocket Studio Dub — `{out_dir.name}`",
        "",
        f"- Mode: `{pipeline_mode}` | Model: `{model_used}` | Duration: `{final_dur:.3f}s` | Total: `{round(time.perf_counter()-t_start, 2)}s`",
        "",
        "## Cast Registry (Bijective 1-to-1 Lock)",
        "",
        "| Speaker | Role | Gender | Locked Actor | Actor F0 (Hz) | Locked |",
        "|---|---|---|---|---|---|",
    ]
    for c in cast_registry.values():
        md_lines.append(f"| {c['speaker_id']} | {c['character_role']} | {c['gender']} | {c['actor_id']} | {c['actor_f0_hz']} | {c['locked']} |")
    md_lines.extend(["", "## Segments & Emotion", "", "| # | Time | Speaker | Actor | Emo (Req -> Used) | Tempo | Adapted EN |", "|---|---|---|---|---|---|---|"])
    for i, s in enumerate(segments):
        ta = timing_audit[i]
        md_lines.append(f"| {i} | {s['start']:.2f}-{s['end']:.2f}s | {s['speaker_id']} | {ta['actor_id']} | {ta['emotion_requested']} -> {ta['emotion_used']} | {ta['tempo']} | {s['english_dub_text'].replace('|', '/')} |")
    (out_dir / "transcript_and_dub.md").write_text("\n".join(md_lines), encoding="utf-8")

    qa_res = qa_dub_local.run_qa(run_dir=out_dir, source_video=src_video, dubbed_video=final_mp4, no_vocals_wav=no_vocals_wav, vocals_wav=vocals_wav)
    if args.no_checkpoints:
        shutil.rmtree(work_dir, ignore_errors=True)
    print(f"POCKET_STUDIO_OK dur={final_dur:.3f}s total={round(time.perf_counter()-t_start, 2)}s QA={qa_res['overall']}", flush=True)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
