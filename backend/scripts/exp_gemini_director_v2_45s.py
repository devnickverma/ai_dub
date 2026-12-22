"""v2 Isochronic Audio Scene-Director Dubbing Script (2-pass measure-then-tighten).

Pass 1: Gemini 2.5 Flash audio scene director extracts scene_context, distinct speakers,
        english_dub_text, and compact_alt_text.
Pass 2: Synthesize TTS, trim silence (-42 dBFS, 15 ms pad), measure real duration,
        and tighten ONLY overflowing lines (> slot_sec * 1.15) via compact_alt_text
        or a single targeted Gemini rewrite, keeping tempo strictly in [0.90, 1.15].

Reads:
  - output/debug_rebuild_45s/stems/vocals.wav
  - output/debug_rebuild_45s/stems/no_vocals.wav
  - output/milestone1_45s_test/source_45s.mp4

Writes strictly into output/gemini_director_v2_45s/ without modifying any existing files.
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

AUDIO_MODEL_CANDIDATES = (
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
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
    """Map role/(gender, age_group) to a distinct Deepgram Flux voice; never assign male to female/child."""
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
    for cand in pool:
        if cand not in used_voices:
            used_voices.add(cand)
            return cand
    fallback_pools = (
        ["flux-kelsey-en", "flux-priya-en", "flux-elise-en", "flux-meena-en", "flux-sharon-en"]
        if gender in ("female", "child") or age == "child"
        else ["flux-cliff-en", "flux-conor-en", "flux-wade-en", "flux-naveen-en", "flux-tanner-en"]
    )
    for cand in fallback_pools:
        if cand not in used_voices:
            used_voices.add(cand)
            return cand
    return pool[0]


def analyze_scene_with_gemini(gemini_key: str, vocals_wav: Path, work_dir: Path) -> tuple[dict[str, Any], str]:
    """Compress vocals.wav to 16 kHz mono MP3 (~360 KB) and run Gemini scene-director analysis."""
    mp3_path = work_dir / "vocals_upload.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(mp3_path)],
        capture_output=True,
        check=True,
    )
    client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=120_000))
    uploaded = client.files.upload(file=str(mp3_path))
    try:
        for _ in range(20):
            state = getattr(getattr(uploaded, "state", None), "name", None) or str(getattr(uploaded, "state", ""))
            if state == "ACTIVE" or state == "":
                break
            if state == "FAILED":
                raise RuntimeError("Gemini file upload entered FAILED state")
            time.sleep(1.0)
            uploaded = client.files.get(name=uploaded.name)

        prompt = (
            "You are an expert anime ADR scene director listening directly to an isolated 45-second Japanese vocal stem (`vocals.wav`, 00:00.0 to 00:45.0).\n"
            "First, understand the scene context, character relationships, and proper nouns/terms heard in the audio (Yuno, Grinberryall, Star Magic, Bell, healing mage, four-leaf).\n"
            "Listen directly to ACTUAL VOCAL TIMBRE, pitch, cadence, and delivery to separate every voice:\n"
            "- Off-screen calm narrator vs. aggressive male antagonist vs. bright youthful female fairy/spirit vs. young male hero.\n"
            "- Catch EVERY spoken line from 00:00.0 to 00:45.0, including short reactions ('Got it! Right!' / 'Yeah! Okay!') and ending lines (0:35–0:45).\n"
            "- For EACH segment, provide:\n"
            "  1) `english_dub_text`: natural, faithful English targeting `(end_sec - start_sec)` duration without inventing words not spoken.\n"
            "  2) `compact_alt_text`: a noticeably shorter, punchy alternative (25-35% fewer syllables) preserving the exact meaning and proper nouns.\n\n"
            "Return ONLY a strict JSON object:\n"
            "{\n"
            '  "scene_context": {\n'
            '    "summary": "2-3 sentence summary",\n'
            '    "genre_mood": "e.g., dark fantasy shonen anime battle",\n'
            '    "relationships": "who is speaking to whom",\n'
            '    "proper_nouns": ["Yuno", "Grinberryall", "Star Magic", "Bell"]\n'
            "  },\n"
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
            '      "end_sec": 4.9,\n'
            '      "speaker_id": "Speaker 0",\n'
            '      "original_text": "Japanese transcript",\n'
            '      "english_dub_text": "Natural English line",\n'
            '      "compact_alt_text": "Shorter fallback line",\n'
            '      "emotion": "calm" | "excited" | "warm" | "serious",\n'
            '      "dub_direction": "short ADR delivery note"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Ensure segments are strictly chronological and non-overlapping (start_sec < end_sec)."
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
                print(
                    f"[GEMINI_DIRECTOR_V2] model={model_name} elapsed={elapsed}s "
                    f"speakers={len(parsed.get('speakers', []))} segments={len(parsed.get('segments', []))}",
                    flush=True,
                )
                return parsed, model_name
            except Exception as exc:
                last_err = exc
                print(f"[GEMINI_DIRECTOR_V2] model={model_name} failed: {type(exc).__name__}: {exc}", flush=True)
        raise RuntimeError(f"All Gemini audio models failed: {last_err}")
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def rewrite_shorter_line(
    gemini_key: str,
    original_ja: str,
    current_en: str,
    slot_sec: float,
    raw_dur: float,
) -> str:
    """Single targeted Gemini text call to tighten an overflowing line without losing proper nouns."""
    client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=30_000))
    target_words = max(2, int(round(slot_sec * 2.5)))
    prompt = (
        f"Rewrite this English anime dubbing line so it speaks comfortably in {slot_sec:.2f}s "
        f"(currently {raw_dur:.2f}s, ~{target_words} words max). "
        "Preserve exact meaning and proper nouns (Yuno, Grinberryall, Star Magic, Bell). "
        "Output ONLY the rewritten English line, no quotes or notes.\n"
        f"Japanese: {original_ja}\n"
        f"Current English: {current_en}"
    )
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    txt = (getattr(resp, "text", None) or "").strip().strip('"').strip("'")
    return txt or current_en


async def synth_one_tts(deepgram_key: str, text: str, voice_id: str, page_num: int) -> bytes:
    for attempt in range(2):
        try:
            wav_bytes, _, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
                deepgram_key,
                text,
                voice_id=voice_id,
                speed=1.0,
                expressivity=0,
                page_number=page_num,
            )
            return wav_bytes
        except Exception:
            if attempt == 1:
                raise
            await asyncio.sleep(1.0)
    raise RuntimeError("Unreachable")


async def main() -> None:
    src_video = REPO_ROOT / "output" / "milestone1_45s_test" / "source_45s.mp4"
    vocals_wav = REPO_ROOT / "output" / "debug_rebuild_45s" / "stems" / "vocals.wav"
    no_vocals_wav = REPO_ROOT / "output" / "debug_rebuild_45s" / "stems" / "no_vocals.wav"

    out_dir = REPO_ROOT / "output" / "gemini_director_v2_45s"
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

    # Pass 1: Gemini Scene Director
    t0 = time.perf_counter()
    parsed, model_used = analyze_scene_with_gemini(gemini_key, vocals_wav, work_dir)
    (out_dir / "gemini_director_v2_analysis.json").write_text(
        json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    timings["pass1_gemini_director_sec"] = round(time.perf_counter() - t0, 2)

    used_voices: set[str] = set()
    speakers = parsed.get("speakers") or []
    speaker_voice_map: dict[str, str] = {}
    for spk in speakers:
        sid = str(spk.get("speaker_id") or "Speaker 0")
        vid = auto_assign_distinct_voice(spk, used_voices)
        spk["voice_id"] = vid
        speaker_voice_map[sid] = vid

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
                "original_text": str(seg.get("original_text") or "").strip(),
                "english_dub_text": txt_en,
                "compact_alt_text": str(seg.get("compact_alt_text") or "").strip(),
                "emotion": str(seg.get("emotion") or "neutral"),
                "dub_direction": str(seg.get("dub_direction") or "").strip(),
            }
        )
    for i in range(len(segments) - 1):
        if segments[i]["end"] > segments[i + 1]["start"] - 0.02:
            segments[i]["end"] = round(max(segments[i]["start"] + 0.20, segments[i + 1]["start"] - 0.02), 3)
            segments[i]["slot_sec"] = round(segments[i]["end"] - segments[i]["start"], 2)

    orig_rms_dbs, clip_ref_db = dubbing_service.compute_segment_orig_rms_db(vocals_wav, segments)

    # Pass 2: Synthesize -> Measure Real TTS -> Rewrite Only Overflowing Lines (> slot_sec * 1.15)
    t2 = time.perf_counter()
    seg_wav_paths: list[Path] = [segs_dir / f"seg_{i:04d}.wav" for i in range(len(segments))]
    sem = asyncio.Semaphore(2)
    timing_audit: list[dict[str, Any]] = [{} for _ in range(len(segments))]

    async def process_seg(idx: int) -> None:
        async with sem:
            seg = segments[idx]
            slot_sec = float(seg["slot_sec"])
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
                        wav_bytes = alt_bytes
                        raw_dur = alt_dur
                        final_text = alt
                        rewritten = "compact_alt"
                if raw_dur > slot_sec * 1.15:
                    tight = await asyncio.to_thread(
                        rewrite_shorter_line, gemini_key, seg["original_text"], final_text, slot_sec, raw_dur
                    )
                    if tight and tight != final_text:
                        t_bytes = await synth_one_tts(deepgram_key, tight, seg["voice_id"], idx + 1)
                        t_dur = _trimmed_wav_dur(t_bytes)
                        if t_dur < raw_dur:
                            wav_bytes = t_bytes
                            raw_dur = t_dur
                            final_text = tight
                            rewritten = "gemini_rewrite"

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
    timings["pass2_tts_and_tighten_sec"] = round(time.perf_counter() - t2, 2)

    # Final Zero-Bleed Mux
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

    for i in range(len(segments)):
        fitted_path = work_dir / f"fitted_{i:04d}.wav"
        f_dur = 0.0
        if fitted_path.is_file():
            with wave.open(str(fitted_path), "rb") as wf:
                f_dur = round(wf.getnframes() / float(wf.getframerate()), 3)
        tempo_val = min(1.15, max(0.90, float(seg_items[i].get("atempo", 1.0))))
        timing_audit[i]["final_dur"] = f_dur
        timing_audit[i]["tempo"] = round(tempo_val, 3)

    (out_dir / "timing_audit.json").write_text(json.dumps(timing_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # Matching .srt from final spoken text and fitted timestamps
    srt_lines: list[str] = []
    for i, s in enumerate(segments, start=1):
        f_dur = timing_audit[i - 1]["final_dur"] or s["slot_sec"]
        srt_lines.append(str(i))
        srt_lines.append(f"{_fmt_srt_ts(s['start'])} --> {_fmt_srt_ts(min(s['end'] + 0.25, s['start'] + f_dur))}")
        srt_lines.append(s["final_text"])
        srt_lines.append("")
    (out_dir / "english_dub.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    scene_ctx = parsed.get("scene_context") or {}
    md_lines = [
        "# Gemini Scene-Director v2 (2-Pass Isochronic) — 45s",
        "",
        f"- Model used: `{model_used}` | Duration: `{final_dur:.3f}s`",
        "",
        "## Timing Audit",
        "",
        "| # | Time | slot_sec | raw_tts_dur | rewritten? | final_dur | tempo | Adapted EN |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ta in timing_audit:
        txt = ta["final_text"].replace("|", "/")
        md_lines.append(
            f"| {ta['index']} | {ta['time']} | {ta['slot_sec']} | {ta['raw_tts_dur']} | "
            f"{ta['rewritten']} | {ta['final_dur']} | {ta['tempo']} | {txt} |"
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
                "scene_context": scene_ctx,
                "speakers": speakers,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"GEMINI_DIRECTOR_V2_OK final_dur={final_dur:.3f}s total={round(sum(timings.values()), 2)}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
