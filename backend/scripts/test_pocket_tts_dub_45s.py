"""Isolated 45s Kyutai Pocket TTS (CPU-only) dubbing test.

Reuses segment timeline/text from output/video_dubbing/latest_45s/ and writes
strictly into output/video_dubbing/pocket_tts_45s/.
"""

import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

os.environ["HF_HOME"] = r"D:\ai_dub_models\huggingface"
os.environ["TORCH_HOME"] = r"D:\ai_dub_models\torch_cache"

import numpy as np
from pocket_tts import TTSModel

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
SCRIPTS_ROOT = REPO_ROOT / "backend" / "scripts"
sys.path.insert(0, str(BACKEND_ROOT))
sys.path.insert(0, str(SCRIPTS_ROOT))

import qa_dub_local
from app.services import dubbing_service, separation_service, video_service

SPEAKER_PRESET_MAP = {
    "Speaker 0": "jean",
    "Speaker 1": "marius",
    "Speaker 2": "alba",
}


def _rms_db(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -90.0
    return round(20.0 * np.log10(float(np.sqrt(np.mean(arr * arr) + 1e-12)) + 1e-12), 2)


def main() -> None:
    t_start = time.perf_counter()
    latest_dir = REPO_ROOT / "output" / "video_dubbing" / "latest_45s"
    out_dir = REPO_ROOT / "output" / "video_dubbing" / "pocket_tts_45s"
    stems_dir = out_dir / "stems"
    work_dir = out_dir / "work"
    segs_dir = work_dir / "segments"
    stems_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)

    src_video = latest_dir / "source_45s.mp4"
    vocals_wav = latest_dir / "stems" / "vocals.wav"
    no_vocals_wav = latest_dir / "stems" / "no_vocals.wav"
    if not vocals_wav.is_file() or not no_vocals_wav.is_file():
        vocals_wav = stems_dir / "vocals.wav"
        no_vocals_wav = stems_dir / "no_vocals.wav"
        if not vocals_wav.is_file() or not no_vocals_wav.is_file():
            src_44k = work_dir / "source_44k.wav"
            separation_service.extract_44k_stereo_audio(src_video, src_44k)
            separation_service.separate_vocals_and_bgm(src_44k, vocals_wav, no_vocals_wav)

    # Load timeline & speaker assignments from latest_45s
    audit_rows = json.loads((latest_dir / "timing_audit.json").read_text(encoding="utf-8"))
    chunk_segs = json.loads((latest_dir / "chunks" / "chunk_00.json").read_text(encoding="utf-8")).get("segments", [])
    segments: list[dict[str, Any]] = []
    for i, a in enumerate(audit_rows):
        tm = a["time"].rstrip("s").split("-")
        st, en = float(tm[0]), float(tm[1])
        spk_id = chunk_segs[i]["speaker_id"] if i < len(chunk_segs) else "Speaker 1"
        segments.append(
            {
                "index": i,
                "start": st,
                "end": en,
                "speaker_id": spk_id,
                "preset": SPEAKER_PRESET_MAP.get(spk_id, "marius"),
                "text": a["after_text"],
            }
        )

    # Load Pocket TTS once on CPU
    model = TTSModel.load_model()
    sr = int(getattr(model, "sample_rate", 24000))
    voice_states: dict[str, Any] = {}
    target_rms_db = -18.0
    speaker_rms_stats: dict[str, dict[str, Any]] = {}

    seg_wav_paths: list[Path] = []
    for seg in segments:
        preset = seg["preset"]
        if preset not in voice_states:
            try:
                voice_states[preset] = model.get_state_for_audio_prompt(preset)
            except Exception:
                preset = "alba" if seg["speaker_id"] == "Speaker 2" else "marius"
                seg["preset"] = preset
                if preset not in voice_states:
                    voice_states[preset] = model.get_state_for_audio_prompt(preset)

        audio_t = model.generate_audio(voice_states[preset], seg["text"])
        arr = audio_t.detach().cpu().numpy().astype(np.float32).reshape(-1)
        trimmed = dubbing_service._trim_tts_silence_42db(arr, sr, pad_ms=15)
        raw_db = _rms_db(trimmed)

        # Per-voice RMS normalization (dry, cap +16 dB, peak-safe)
        gain_db = max(-6.0, min(16.0, target_rms_db - raw_db))
        gain_lin = 10.0 ** (gain_db / 20.0)
        normed = np.clip(trimmed * gain_lin, -0.95, 0.95)
        norm_db = _rms_db(normed)

        sp_stat = speaker_rms_stats.setdefault(
            seg["speaker_id"],
            {"preset": preset, "before_dbs": [], "after_dbs": []},
        )
        sp_stat["before_dbs"].append(raw_db)
        sp_stat["after_dbs"].append(norm_db)

        raw_wav = segs_dir / f"seg_{seg['index']:04d}_raw.wav"
        clean_wav = segs_dir / f"seg_{seg['index']:04d}.wav"
        pcm16 = np.clip(normed * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(raw_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

        # Light dry CPU cleanup: 80 Hz highpass (no reverb/echo)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_wav), "-af", "highpass=f=80", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(clean_wav)],
            capture_output=True,
            check=True,
        )
        raw_wav.unlink(missing_ok=True)
        seg_wav_paths.append(clean_wav)

    del voice_states, model

    seg_items = [
        {
            "wav_path": str(seg_wav_paths[i]),
            "start_sec": segments[i]["start"],
            "end_sec": segments[i]["end"],
            "orig_rms_db": -18.0,
        }
        for i in range(len(segments))
    ]
    final_mp4 = out_dir / "final_dubbed.mp4"
    final_dur = dubbing_service.build_final_dubbed_video(
        src_video,
        seg_items,
        final_mp4,
        work_dir,
        bg_volume=0.8,
        has_source_audio=True,
        clip_ref_db=-18.0,
        no_vocals_wav=no_vocals_wav,
    )

    rms_summary = {
        spk: {
            "preset": st["preset"],
            "avg_before_db": round(sum(st["before_dbs"]) / len(st["before_dbs"]), 2),
            "avg_after_db": round(sum(st["after_dbs"]) / len(st["after_dbs"]), 2),
        }
        for spk, st in sorted(speaker_rms_stats.items())
    }
    (out_dir / "rms_report.json").write_text(json.dumps(rms_summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Pocket TTS 45s Dubbing Test",
        "",
        f"- Duration: `{final_dur:.3f}s` | Total time: `{round(time.perf_counter()-t_start, 2)}s`",
        "",
        "## Per-Speaker RMS Normalization",
        "",
        "| Speaker | Preset | Avg RMS Before (dBFS) | Avg RMS After (dBFS) |",
        "|---|---|---|---|",
    ]
    for spk, st in rms_summary.items():
        md_lines.append(f"| {spk} | {st['preset']} | {st['avg_before_db']} | {st['avg_after_db']} |")
    md_lines.extend(["", "## Segments", "", "| # | Time | Speaker | Voice | Tempo | Subtitle Seen | Adapted EN |", "|---|---|---|---|---|---|---|"])
    for i, s in enumerate(segments):
        t_v = round(float(seg_items[i].get("atempo", 1.0)), 3)
        txt = s["text"].replace("|", "/")
        md_lines.append(f"| {i} | {s['start']:.2f}-{s['end']:.2f}s | {s['speaker_id']} | pocket:{s['preset']} | {t_v} | {txt} | {txt} |")
    (out_dir / "transcript_and_dub.md").write_text("\n".join(md_lines), encoding="utf-8")

    qa_res = qa_dub_local.run_qa(
        run_dir=out_dir,
        source_video=src_video,
        dubbed_video=final_mp4,
        no_vocals_wav=no_vocals_wav,
        vocals_wav=vocals_wav,
        baseline_path=latest_dir / "qa_summary.json",
    )
    print(f"POCKET_DUB_45S_OK dur={final_dur:.3f}s QA={qa_res['overall']}", flush=True)


if __name__ == "__main__":
    main()
