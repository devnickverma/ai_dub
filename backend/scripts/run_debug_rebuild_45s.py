"""Local 45s rebuild runner with editable per-segment voice overrides (--overrides).

Normal run: runs Stage 0 (STT vocal cleanup) -> Stage 1 (Deepgram Nova-3) -> Stage 2 (Gemini)
and writes `segments_editable.json`, then runs Stage 3 (TTS) + Stage 4 (Mux).

Override run (`--overrides output/debug_rebuild_45s/segments_editable.json`):
skips Stage 0/1/2 and re-runs ONLY Stage 3 (TTS) + Stage 4 (Mux) in seconds.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import settings
from app.core.crypto import decrypt_secret
from app.core.database import SessionLocal
from app.models.entities import UserIntegration
from app.services import deepgram_service, dubbing_service, separation_service


def rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


async def main() -> None:
    ap = argparse.ArgumentParser(description="45s local dubbing rebuild with per-segment voice overrides.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "output" / "debug_rebuild_45s"))
    ap.add_argument("--overrides", default=None, help="Path to segments_editable.json to re-run only Stage 3+4")
    args = ap.parse_args()

    source_video = REPO_ROOT / "output" / "milestone1_45s_test" / "source_45s.mp4"
    out_dir = Path(args.out_dir)
    stems_dir = out_dir / "stems"
    work_dir = out_dir / "work"
    segs_dir = work_dir / "segments"
    segs_dir.mkdir(parents=True, exist_ok=True)

    vocals_44k = stems_dir / "vocals.wav"
    no_vocals_44k = stems_dir / "no_vocals.wav"
    stt_wav = work_dir / "stt_vocals_enh_16k.wav"
    final_mp4 = out_dir / "final_dubbed_45s.mp4"
    editable_path = out_dir / "segments_editable.json"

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

    if args.overrides:
        override_path = Path(args.overrides)
        editable_rows = json.loads(override_path.read_text(encoding="utf-8"))
        utterances = [
            {
                "index": int(r["index"]),
                "start": float(r["start"]),
                "end": float(r["end"]),
                "speaker_label": str(r["speaker"]),
                "source_text": str(r["original_text"]),
                "voice_id": str(r["voice_id"]),
                "orig_rms_db": r.get("orig_rms_db"),
                "onset_snap_ms": r.get("onset_snap_ms", 0.0),
            }
            for r in editable_rows
        ]
        adapted_lines = [str(r["dubbed_text"]) for r in editable_rows]
        orig_rms_dbs = [r.get("orig_rms_db") for r in editable_rows]
        clip_ref_db = -16.0
        if stt_wav.is_file() and all(x is None for x in orig_rms_dbs):
            orig_rms_dbs, clip_ref_db = dubbing_service.compute_segment_orig_rms_db(stt_wav, utterances)
        elif any(x is not None for x in orig_rms_dbs):
            valid = [float(x) for x in orig_rms_dbs if x is not None]
            clip_ref_db = sorted(valid)[int(len(valid) * 0.85)] if valid else -16.0
        print(f"[OVERRIDES] Loaded {len(utterances)} segments from {override_path} (skipping Stage 0/1/2)", flush=True)
    else:
        t0 = time.perf_counter()
        separation_service.prepare_stt_vocals_16k(vocals_44k, stt_wav)
        timings["stage0_stt_prep_sec"] = round(time.perf_counter() - t0, 2)

        t1 = time.perf_counter()
        utterances = await dubbing_service.transcribe_deepgram_nova3(deepgram_key, stt_wav.read_bytes())
        utterances = dubbing_service.snap_segments_to_vocal_onset(stt_wav, utterances, window_ms=150)
        speaker_profiles = dubbing_service.estimate_speaker_f0_and_assign_voices(stt_wav, utterances)
        orig_rms_dbs, clip_ref_db = dubbing_service.compute_segment_orig_rms_db(stt_wav, utterances)
        timings["stage1_stt_sec"] = round(time.perf_counter() - t1, 2)

        t2 = time.perf_counter()
        speaker_profiles = await dubbing_service.confirm_speaker_genders_with_gemini(
            gemini_key, speaker_profiles, utterances
        )
        speaker_map = {lbl: prof["voice_id"] for lbl, prof in speaker_profiles.items()}
        adapted_lines = await dubbing_service.adapt_dubbing_batch(
            api_key=gemini_key, items=utterances, target_language="EN"
        )
        timings["stage2_adapt_sec"] = round(time.perf_counter() - t2, 2)

        editable_rows = []
        for i, u in enumerate(utterances):
            vid = speaker_map.get(u["speaker_label"], "flux-cliff-en")
            u["voice_id"] = vid
            editable_rows.append(
                {
                    "index": i,
                    "start": u["start"],
                    "end": u["end"],
                    "speaker": u["speaker_label"],
                    "voice_id": vid,
                    "original_text": u["source_text"],
                    "dubbed_text": adapted_lines[i],
                    "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None,
                    "onset_snap_ms": u.get("onset_snap_ms", 0.0),
                }
            )
        editable_path.write_text(json.dumps(editable_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[EDITABLE] Saved {len(editable_rows)} segments -> {editable_path}", flush=True)

    # Stage 3: TTS
    t3 = time.perf_counter()
    seg_wav_paths: list[Path] = [segs_dir / f"seg_{i:04d}.wav" for i in range(len(utterances))]
    sem = asyncio.Semaphore(2)

    async def synth_one(idx: int) -> None:
        async with sem:
            utt = utterances[idx]
            voice_id = utt.get("voice_id") or "flux-cliff-en"
            for attempt in range(2):
                try:
                    wav_bytes, _, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
                        deepgram_key,
                        adapted_lines[idx],
                        voice_id=voice_id,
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

    await asyncio.gather(*(synth_one(i) for i in range(len(utterances))))
    timings["stage3_tts_sec"] = round(time.perf_counter() - t3, 2)

    # Stage 4: Mux
    t4 = time.perf_counter()
    seg_items = [
        {
            "wav_path": str(seg_wav_paths[i]),
            "start_sec": utterances[i]["start"],
            "end_sec": utterances[i]["end"],
            "orig_rms_db": orig_rms_dbs[i] if i < len(orig_rms_dbs) else None,
        }
        for i in range(len(utterances))
    ]
    final_dur = dubbing_service.build_final_dubbed_video(
        source_video,
        seg_items,
        final_mp4,
        work_dir,
        bg_volume=0.8,
        has_source_audio=True,
        clip_ref_db=clip_ref_db,
        no_vocals_wav=no_vocals_44k,
    )
    timings["stage4_mux_sec"] = round(time.perf_counter() - t4, 2)

    md_lines = [
        "# Debug Rebuild 45s — Transcript & Dub",
        "",
        f"- Models dir: `{settings.effective_models_dir}`",
        f"- Segments: `{len(utterances)}` | Duration: `{final_dur:.3f}s`",
        "",
        "| # | Time | Speaker | Voice | Onset Snap (ms) | Orig dB | Dub dB | Tempo | Source | Adapted EN |",
        "|---|------|---------|-------|-----------------|---------|--------|-------|--------|------------|",
    ]
    for i, u in enumerate(utterances):
        vid = u.get("voice_id") or "flux-cliff-en"
        snap = u.get("onset_snap_ms", 0.0)
        odb = orig_rms_dbs[i] if i < len(orig_rms_dbs) and orig_rms_dbs[i] is not None else 0.0
        ddb = seg_items[i].get("dub_rms_db_after", 0.0)
        t_val = seg_items[i].get("atempo", 1.0)
        src_t = str(u["source_text"]).replace("|", "/")
        adp = adapted_lines[i].replace("|", "/")
        md_lines.append(
            f"| {i} | {u['start']:.2f}-{u['end']:.2f}s | {u['speaker_label']} | {vid} | {snap} | {odb} | {ddb} | {t_val} | {src_t} | {adp} |"
        )
    (out_dir / "transcript_and_dub.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps({"timings_sec": timings, "total_sec": round(sum(timings.values()), 2), "peak_ram_mb": rss_mb(), "final_dur": final_dur}, indent=2),
        encoding="utf-8",
    )
    print(f"REBUILD_OK final_dur={final_dur:.3f}s total={round(sum(timings.values()), 2)}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
