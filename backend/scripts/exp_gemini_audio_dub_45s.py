"""Standalone, non-destructive experiment: Gemini Multimodal Audio Understanding
for zero-override speaker diarization, off-screen narrator detection, and voice casting.

Reads:
  - output/debug_rebuild_45s/stems/vocals.wav
  - output/debug_rebuild_45s/stems/no_vocals.wav
  - output/milestone1_45s_test/source_45s.mp4

Writes strictly into output/gemini_audio_exp_45s/ without modifying any existing pipeline files.
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import psutil
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import settings
from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal
from app.models.entities import UserIntegration
from app.services import deepgram_service, dubbing_service

ROLE_VOICE_POOLS: dict[str, list[str]] = {
    "young_female": ["flux-kelsey-en", "flux-priya-en"],
    "child": ["flux-kelsey-en", "flux-priya-en"],
    "adult_female": ["flux-elise-en", "flux-meena-en"],
    "narrator_female": ["flux-elise-en", "flux-meena-en"],
    "young_male": ["flux-wade-en", "flux-naveen-en"],
    "adult_male": ["flux-cliff-en", "flux-conor-en"],
    "narrator_male": ["flux-cliff-en", "flux-conor-en"],
}

AUDIO_MODEL_CANDIDATES = (
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
)


def rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def auto_assign_voice(spk: dict[str, Any], role_counts: dict[str, int]) -> str:
    """Map suggested_tts_role / (gender, age_group) to Deepgram Flux voices; never give male to female/child."""
    role = str(spk.get("suggested_tts_role") or "").strip().lower()
    gender = str(spk.get("gender") or "").strip().lower()
    age = str(spk.get("age_group") or "").strip().lower()
    is_narr = bool(spk.get("is_narrator"))

    if gender in ("female", "child") or age == "child":
        if role not in ("young_female", "child", "adult_female", "narrator_female"):
            if age == "child":
                role = "child"
            elif age in ("teen", "young_adult"):
                role = "young_female"
            elif is_narr:
                role = "narrator_female"
            else:
                role = "adult_female"
    elif role not in ROLE_VOICE_POOLS:
        if is_narr:
            role = "narrator_male"
        elif age in ("teen", "young_adult"):
            role = "young_male"
        else:
            role = "adult_male"

    pool = ROLE_VOICE_POOLS.get(role, ROLE_VOICE_POOLS["adult_male"])
    idx = role_counts.get(role, 0)
    role_counts[role] = idx + 1
    return pool[idx % len(pool)]


def analyze_vocals_with_gemini(gemini_key: str, vocals_wav: Path, work_dir: Path) -> tuple[dict[str, Any], str, str]:
    """Compress vocals.wav to 16kHz mono MP3 (~360 KB) and upload to Gemini Files API."""
    import subprocess

    mp3_path = work_dir / "vocals_upload.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(mp3_path)],
        capture_output=True,
        check=True,
    )
    client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=120_000))
    uploaded = client.files.upload(file=str(mp3_path))
    try:
        # Poll briefly if file is still processing
        for _ in range(20):
            state = getattr(getattr(uploaded, "state", None), "name", None) or str(getattr(uploaded, "state", ""))
            if state == "ACTIVE" or state == "":
                break
            if state == "FAILED":
                raise RuntimeError("Gemini file upload entered FAILED state")
            time.sleep(1.0)
            uploaded = client.files.get(name=uploaded.name)

        prompt = (
            "You are an expert anime dubbing director listening directly to an isolated 45-second Japanese vocal stem (`vocals.wav`, 00:00.0 to 00:45.0).\n"
            "Listen carefully to the ACTUAL AUDIO TIMBRE, pitch, cadence, and delivery—NOT just the words—to identify every distinct voice:\n"
            "- Notice if there is a calm off-screen narrator at the beginning.\n"
            "- Notice any bright/high-pitched female or fairy/spirit voice (including around 0:18–0:21 AND short reactions like 'yes'/'right'/'はい' around 0:31–0:33).\n"
            "- Notice all male character voices, including the ending lines from 0:35 to 0:45.\n\n"
            "Return ONLY a strict JSON object with this exact schema:\n"
            "{\n"
            '  "speakers": [\n'
            "    {\n"
            '      "speaker_id": "Speaker 0",\n'
            '      "gender": "male" | "female" | "child" | "unknown",\n'
            '      "age_group": "child" | "teen" | "young_adult" | "adult" | "elder",\n'
            '      "is_narrator": true | false,\n'
            '      "voice_description": "concise timbre/emotion description",\n'
            '      "suggested_tts_role": "narrator_male" | "narrator_female" | "adult_male" | "young_male" | "adult_female" | "young_female" | "child"\n'
            "    }\n"
            "  ],\n"
            '  "segments": [\n'
            "    {\n"
            '      "start_sec": 0.8,\n'
            '      "end_sec": 1.7,\n'
            '      "speaker_id": "Speaker 0",\n'
            '      "original_text": "Japanese transcript",\n'
            '      "english_dub_text": "Natural, lip-sync-friendly English translation fitting the slot duration",\n'
            '      "emotion": "calm" | "excited" | "warm" | "serious"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Cover EVERY spoken line from 00:00.0 to 00:45.0 in chronological order with non-overlapping start_sec < end_sec."
        )

        last_err: Exception | None = None
        for model_name in AUDIO_MODEL_CANDIDATES:
            try:
                t0 = time.perf_counter()
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[uploaded, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                raw_text = (getattr(resp, "text", None) or "").strip()
                if raw_text.startswith("```"):
                    raw_text = re.sub(r"^```[a-zA-Z]*\s*", "", raw_text)
                    raw_text = re.sub(r"\s*```$", "", raw_text).strip()
                parsed = json.loads(raw_text)
                elapsed = round(time.perf_counter() - t0, 2)
                print(f"[GEMINI_AUDIO] model={model_name} elapsed={elapsed}s speakers={len(parsed.get('speakers', []))} segments={len(parsed.get('segments', []))}", flush=True)
                return parsed, raw_text, model_name
            except Exception as exc:
                last_err = exc
                print(f"[GEMINI_AUDIO] model={model_name} failed: {type(exc).__name__}: {exc}", flush=True)
        raise RuntimeError(f"All Gemini audio models failed: {last_err}")
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


async def main() -> None:
    src_video = REPO_ROOT / "output" / "milestone1_45s_test" / "source_45s.mp4"
    vocals_wav = REPO_ROOT / "output" / "debug_rebuild_45s" / "stems" / "vocals.wav"
    no_vocals_wav = REPO_ROOT / "output" / "debug_rebuild_45s" / "stems" / "no_vocals.wav"

    out_dir = REPO_ROOT / "output" / "gemini_audio_exp_45s"
    work_dir = out_dir / "work"
    segs_dir = work_dir / "segments"
    segs_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = out_dir / "final_dubbed_45s.mp4"

    db = SessionLocal()
    try:
        integ = (
            db.query(UserIntegration)
            .filter(
                UserIntegration.gemini_key_encrypted.isnot(None),
                UserIntegration.deepgram_key_encrypted.isnot(None),
            )
            .first()
        )
        if not integ:
            raise RuntimeError("No saved Gemini + Deepgram integration keys found in DB.")
        gemini_key = decrypt_secret(integ.gemini_key_encrypted)
        deepgram_key = decrypt_secret(integ.deepgram_key_encrypted)
    finally:
        db.close()

    timings: dict[str, float] = {}

    # 1. Gemini Multimodal Audio Analysis
    t0 = time.perf_counter()
    parsed, raw_text, model_used = analyze_vocals_with_gemini(gemini_key, vocals_wav, work_dir)
    (out_dir / "gemini_raw_analysis.json").write_text(
        json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    timings["stage1_gemini_audio_sec"] = round(time.perf_counter() - t0, 2)

    # 2. Automatic Voice Mapping
    role_counts: dict[str, int] = {}
    speakers = parsed.get("speakers") or []
    speaker_voice_map: dict[str, str] = {}
    for spk in speakers:
        sid = str(spk.get("speaker_id") or "Speaker 0")
        vid = auto_assign_voice(spk, role_counts)
        spk["voice_id"] = vid
        speaker_voice_map[sid] = vid

    raw_segments = sorted(parsed.get("segments") or [], key=lambda s: float(s.get("start_sec", 0.0)))
    # Clamp any minor overlaps cleanly
    segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(raw_segments):
        st = max(0.0, float(seg.get("start_sec", 0.0)))
        en = max(st + 0.20, float(seg.get("end_sec", st + 0.8)))
        txt_en = str(seg.get("english_dub_text") or "").strip()
        if not txt_en:
            continue
        segments.append(
            {
                "index": len(segments),
                "start": round(st, 3),
                "end": round(en, 3),
                "speaker_id": str(seg.get("speaker_id") or "Speaker 0"),
                "voice_id": speaker_voice_map.get(str(seg.get("speaker_id") or "Speaker 0"), "flux-cliff-en"),
                "original_text": str(seg.get("original_text") or "").strip(),
                "english_dub_text": txt_en,
                "emotion": str(seg.get("emotion") or "neutral"),
            }
        )
    for i in range(len(segments) - 1):
        if segments[i]["end"] > segments[i + 1]["start"] - 0.02:
            segments[i]["end"] = round(max(segments[i]["start"] + 0.15, segments[i + 1]["start"] - 0.02), 3)

    orig_rms_dbs, clip_ref_db = dubbing_service.compute_segment_orig_rms_db(vocals_wav, segments)

    # 3. Synthesize with Deepgram Flux (concurrency 2, 1 retry)
    t3 = time.perf_counter()
    seg_wav_paths: list[Path] = [segs_dir / f"seg_{i:04d}.wav" for i in range(len(segments))]
    sem = asyncio.Semaphore(2)

    async def synth_one(idx: int) -> None:
        async with sem:
            seg = segments[idx]
            for attempt in range(2):
                try:
                    wav_bytes, _, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
                        deepgram_key,
                        seg["english_dub_text"],
                        voice_id=seg["voice_id"],
                        speed=1.0,
                        expressivity=0,
                        page_number=idx + 1,
                    )
                    seg_wav_paths[idx].write_bytes(wav_bytes)
                    return
                except Exception:
                    if attempt == 1:
                        raise
                    await asyncio.sleep(1.0)

    await asyncio.gather(*(synth_one(i) for i in range(len(segments))))
    timings["stage3_tts_sec"] = round(time.perf_counter() - t3, 2)

    # 4. Zero-Bleed Mux
    t4 = time.perf_counter()
    seg_items = [
        {
            "wav_path": str(seg_wav_paths[i]),
            "start_sec": segments[i]["start"],
            "end_sec": segments[i]["end"],
            "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None,
        }
        for i in range(len(segments))
    ]
    final_dur = dubbing_service.build_final_dubbed_video(
        src_video,
        seg_items,
        final_mp4,
        work_dir,
        bg_volume=0.8,
        has_source_audio=True,
        clip_ref_db=clip_ref_db,
        no_vocals_wav=no_vocals_wav,
    )
    timings["stage4_mux_sec"] = round(time.perf_counter() - t4, 2)

    # 5. Write transcript_and_dub.md + metrics.json
    md_lines = [
        "# Gemini Multimodal Audio Experiment — 45s",
        "",
        f"- Model used: `{model_used}`",
        f"- Speakers detected: `{len(speakers)}` | Segments: `{len(segments)}` | Duration: `{final_dur:.3f}s`",
        "",
        "## Detected Speakers",
        "",
        "| Speaker | Gender | Age Group | Narrator | Suggested Role | Voice ID | Description |",
        "|---|---|---|---|---|---|---|",
    ]
    for spk in speakers:
        desc = str(spk.get("voice_description") or "").replace("|", "/")
        md_lines.append(
            f"| {spk.get('speaker_id')} | {spk.get('gender')} | {spk.get('age_group')} | "
            f"{spk.get('is_narrator')} | {spk.get('suggested_tts_role')} | {spk.get('voice_id')} | {desc} |"
        )
    md_lines.extend(
        [
            "",
            "## Segments",
            "",
            "| # | Time | Speaker | Voice | Emotion | Orig dB | Dub dB | Tempo | Source | Adapted EN |",
            "|---|------|---------|-------|---------|---------|--------|-------|--------|------------|",
        ]
    )
    for i, s in enumerate(segments):
        odb = orig_rms_dbs[i] if i < len(orig_rms_dbs) else 0.0
        ddb = seg_items[i].get("dub_rms_db_after", 0.0)
        t_val = seg_items[i].get("atempo", 1.0)
        src_t = s["original_text"].replace("|", "/")
        adp = s["english_dub_text"].replace("|", "/")
        md_lines.append(
            f"| {i} | {s['start']:.2f}-{s['end']:.2f}s | {s['speaker_id']} | {s['voice_id']} | "
            f"{s['emotion']} | {odb} | {ddb} | {t_val} | {src_t} | {adp} |"
        )
    (out_dir / "transcript_and_dub.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "model_used": model_used,
                "timings_sec": timings,
                "total_sec": round(sum(timings.values()), 2),
                "peak_ram_mb": rss_mb(),
                "final_dur": final_dur,
                "speakers": speakers,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"GEMINI_EXP_OK final_dur={final_dur:.3f}s total={round(sum(timings.values()), 2)}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
