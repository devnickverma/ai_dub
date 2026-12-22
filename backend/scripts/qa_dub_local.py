"""Zero-LLM, offline deterministic QA & comparison verifier for local dubbing runs.

Reads local files only (no LLM calls, no network calls). Writes `qa_summary.json`
and `qa_report.md` into `--run-dir` and prints a concise PASS / WARN / FAIL table
with exact timestamps for manual listening.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np


def _probe_duration(path: Path) -> Optional[float]:
    if not path.is_file():
        return None
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and res.stdout.strip():
        try:
            return float(res.stdout.strip())
        except ValueError:
            return None
    return None


def _load_audio_16k_mono(path: Path) -> tuple[np.ndarray, int]:
    """Decode any WAV/MP4 audio to 16 kHz mono float32 in [-1, 1]."""
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        if sr == 16000:
            return arr, 16000

    with tempfile.TemporaryDirectory() as tmp:
        tmp_wav = Path(tmp) / "dec_16k.wav"
        res = subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp_wav)],
            capture_output=True,
        )
        if res.returncode != 0 or not tmp_wav.is_file():
            return np.array([], dtype=np.float32), 16000
        with wave.open(str(tmp_wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return arr, 16000


def _rms_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    return round(max(-90.0, float(20.0 * np.log10(rms + 1e-12))), 2)


def _peak_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -90.0
    pk = float(np.max(np.abs(samples)))
    return round(max(-90.0, float(20.0 * np.log10(pk + 1e-12))), 2)


def parse_transcript_md(md_path: Path) -> list[dict[str, Any]]:
    """Parse segment rows from transcript_and_dub.md (supports Milestone 1/2/3 tables)."""
    if not md_path.is_file():
        return []
    lines = md_path.read_text(encoding="utf-8").splitlines()
    segments: list[dict[str, Any]] = []
    in_seg_table = False
    headers: list[str] = []

    for line in lines:
        s = line.strip()
        if not s.startswith("|"):
            if in_seg_table and segments:
                break
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells and cells[0] == "#":
            in_seg_table = True
            headers = [c.lower() for c in cells]
            continue
        if in_seg_table and set("".join(cells)) <= {"-", ":", " "}:
            continue
        if in_seg_table and len(cells) >= 6 and cells[0].isdigit():
            row = dict(zip(headers, cells))
            tm = re.match(r"([\d.]+)\s*-\s*([\d.]+)s?", row.get("time", ""))
            if not tm:
                continue
            st, en = float(tm.group(1)), float(tm.group(2))
            def _f(key: str, default: float = 0.0) -> float:
                try:
                    return float(row.get(key, default))
                except (TypeError, ValueError):
                    return default

            segments.append(
                {
                    "index": int(cells[0]),
                    "start": st,
                    "end": en,
                    "speaker_label": row.get("speaker", "Speaker 0"),
                    "voice_id": row.get("voice", ""),
                    "tempo": _f("tempo", 1.0),
                    "orig_db": _f("orig db", -24.0),
                    "dub_db": _f("dub db", -24.0),
                    "text": row.get("adapted en", row.get("text", "")),
                }
            )
    return segments


def run_qa(
    run_dir: Path,
    source_video: Optional[Path] = None,
    dubbed_video: Optional[Path] = None,
    no_vocals_wav: Optional[Path] = None,
    vocals_wav: Optional[Path] = None,
    baseline_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run all deterministic zero-LLM QA checks on a local dubbing run directory."""
    run_dir = run_dir.resolve()
    repo_root = run_dir.parent.parent if run_dir.parent.name == "output" else Path.cwd()
    m1_dir = repo_root / "output" / "milestone1_45s_test"

    if dubbed_video is None:
        for cand in ("final_dubbed_45s.mp4", "final_dubbed.mp4"):
            if (run_dir / cand).is_file():
                dubbed_video = run_dir / cand
                break
    if source_video is None:
        for cand in (run_dir / "source_45s.mp4", run_dir / "source.mp4", m1_dir / "source_45s.mp4"):
            if cand.is_file():
                source_video = cand
                break
    if no_vocals_wav is None:
        for cand in (run_dir / "stems" / "no_vocals.wav", m1_dir / "stems" / "no_vocals.wav"):
            if cand.is_file():
                no_vocals_wav = cand
                break
    if vocals_wav is None:
        for cand in (run_dir / "stems" / "vocals.wav", m1_dir / "stems" / "vocals.wav"):
            if cand.is_file():
                vocals_wav = cand
                break

    if dubbed_video is None or not dubbed_video.is_file():
        raise FileNotFoundError(f"Dubbed video not found in {run_dir}")

    segments = parse_transcript_md(run_dir / "transcript_and_dub.md")
    dub_samples, sr = _load_audio_16k_mono(dubbed_video)
    bg_samples, _ = _load_audio_16k_mono(no_vocals_wav) if no_vocals_wav and no_vocals_wav.is_file() else (np.array([], dtype=np.float32), sr)
    voc_samples, _ = _load_audio_16k_mono(vocals_wav) if vocals_wav and vocals_wav.is_file() else (np.array([], dtype=np.float32), sr)

    src_dur = _probe_duration(source_video) if source_video else None
    dub_dur = _probe_duration(dubbed_video) or (len(dub_samples) / float(sr) if dub_samples.size else 0.0)

    checks: list[dict[str, Any]] = []
    flagged_timestamps: list[dict[str, Any]] = []

    # 1. Duration & tail check
    dur_delta = round(abs((src_dur or dub_dur) - dub_dur), 3)
    tail_win = 6.0
    t_tail_start = max(0.0, dub_dur - tail_win)
    t_tail_end = max(t_tail_start + 0.2, dub_dur - 0.1)
    i0, i1 = int(t_tail_start * sr), int(t_tail_end * sr)
    dub_tail_db = _rms_db(dub_samples[i0:i1]) if i1 > i0 else -90.0
    bg_tail_db = _rms_db(bg_samples[i0:min(len(bg_samples), i1)]) if bg_samples.size and i1 > i0 else None

    tail_status = "PASS"
    tail_notes = []
    if src_dur is not None and dur_delta > 0.35:
        tail_status = "FAIL"
        tail_notes.append(f"duration delta {dur_delta}s > 0.35s")
    elif src_dur is not None and dur_delta > 0.15:
        tail_status = "WARN"
        tail_notes.append(f"duration delta {dur_delta}s > 0.15s")

    if bg_tail_db is not None and bg_tail_db > -50.0 and dub_tail_db < -55.0:
        tail_status = "FAIL"
        tail_notes.append(f"muted tail ({dub_tail_db} dBFS vs bg {bg_tail_db} dBFS)")
        flagged_timestamps.append({"time_sec": round(t_tail_start, 2), "check": "duration_and_tail", "detail": tail_notes[-1]})

    checks.append(
        {
            "name": "duration_and_tail",
            "status": tail_status,
            "detail": (
                f"src={src_dur}s, dub={round(dub_dur, 3)}s, delta={dur_delta}s, "
                f"tail_rms={dub_tail_db} dBFS (bg={bg_tail_db} dBFS)"
                + (f" [{'; '.join(tail_notes)}]" if tail_notes else "")
            ),
            "metrics": {"src_dur": src_dur, "dub_dur": round(dub_dur, 3), "delta_sec": dur_delta, "dub_tail_db": dub_tail_db, "bg_tail_db": bg_tail_db},
        }
    )

    # 2. Segment timing & sync drift
    overlaps = 0
    high_stretch = 0
    drift_count = 0
    for idx, seg in enumerate(segments):
        slot_dur = max(0.1, seg["end"] - seg["start"])
        if idx + 1 < len(segments) and seg["end"] > segments[idx + 1]["start"] + 0.01:
            overlaps += 1
            flagged_timestamps.append({"time_sec": seg["end"], "check": "segment_overlap", "detail": f"seg {idx} overlaps seg {idx+1}"})
        tempo = float(seg.get("tempo") or 1.0)
        if tempo < 0.90 or tempo > 1.18:
            high_stretch += 1
            flagged_timestamps.append({"time_sec": seg["start"], "check": "high_stretch", "detail": f"seg {idx} tempo={tempo}"})
        fit_wav = run_dir / "work" / f"fitted_{idx:04d}.wav"
        if fit_wav.is_file():
            fdur = _probe_duration(fit_wav) or 0.0
            if fdur > slot_dur + 0.40:
                drift_count += 1
                flagged_timestamps.append({"time_sec": seg["start"], "check": "sync_drift", "detail": f"seg {idx} fitted {fdur:.2f}s > slot {slot_dur:.2f}s"})

    timing_status = "FAIL" if overlaps > 0 else ("WARN" if (high_stretch > 0 or drift_count > 0) else "PASS")
    checks.append(
        {
            "name": "segment_timing_and_drift",
            "status": timing_status,
            "detail": f"segments={len(segments)}, overlaps={overlaps}, high_stretch={high_stretch}, drift={drift_count}",
            "metrics": {"segments": len(segments), "overlaps": overlaps, "high_stretch": high_stretch, "drift": drift_count},
        }
    )

    # 3. Gap & bleed check
    bleed_gaps = 0
    checked_gaps = 0
    if segments and dub_samples.size and bg_samples.size and voc_samples.size:
        cursor = 0.0
        gap_windows = []
        for seg in segments:
            if seg["start"] - cursor >= 0.55:
                gap_windows.append((cursor + 0.1, seg["start"] - 0.1))
            cursor = max(cursor, seg["end"])
        if dub_dur - cursor >= 0.55:
            gap_windows.append((cursor + 0.1, dub_dur - 0.1))
        for gs, ge in gap_windows:
            g0, g1 = int(gs * sr), int(ge * sr)
            if g1 <= g0:
                continue
            checked_gaps += 1
            d_db = _rms_db(dub_samples[g0:min(len(dub_samples), g1)])
            b_db = _rms_db(bg_samples[g0:min(len(bg_samples), g1)])
            v_db = _rms_db(voc_samples[g0:min(len(voc_samples), g1)])
            if d_db > -38.0 and v_db > b_db + 3.0 and d_db > b_db + 8.0:
                bleed_gaps += 1
                flagged_timestamps.append({"time_sec": round(gs, 2), "check": "gap_bleed", "detail": f"gap {gs:.2f}-{ge:.2f}s dub={d_db}dB vs bg={b_db}dB"})

    bleed_status = "FAIL" if bleed_gaps >= 2 else ("WARN" if bleed_gaps == 1 else "PASS")
    checks.append(
        {
            "name": "gap_and_bleed",
            "status": bleed_status,
            "detail": f"checked_gaps={checked_gaps}, bleed_flags={bleed_gaps}",
            "metrics": {"checked_gaps": checked_gaps, "bleed_flags": bleed_gaps},
        }
    )

    # 4. Level & clipping check
    sample_peak = _peak_db(dub_samples)
    integrated_rms = _rms_db(dub_samples)
    loudness_jumps = 0
    for i in range(1, len(segments)):
        if abs(segments[i]["dub_db"] - segments[i - 1]["dub_db"]) > 12.0:
            loudness_jumps += 1
            flagged_timestamps.append({"time_sec": segments[i]["start"], "check": "loudness_jump", "detail": f"seg {i-1}->{i} jump >12 dB"})

    lvl_status = "FAIL" if sample_peak >= -0.1 else ("WARN" if (sample_peak >= -0.5 or loudness_jumps > 1) else "PASS")
    checks.append(
        {
            "name": "level_and_clipping",
            "status": lvl_status,
            "detail": f"peak={sample_peak} dBFS, integrated_rms={integrated_rms} dBFS, adj_jumps={loudness_jumps}",
            "metrics": {"peak_dbfs": sample_peak, "integrated_rms_dbfs": integrated_rms, "adj_jumps": loudness_jumps},
        }
    )

    # 5. Voice-slot & text-pacing sanity (no LLM)
    empty_lines = 0
    pacing_flags = 0
    spk_rms_jumps = 0
    last_spk_db: dict[str, float] = {}
    for seg in segments:
        txt = seg.get("text", "").strip()
        words = [w for w in re.split(r"\s+", re.sub(r"[^\w\s']", " ", txt)) if w]
        if not words:
            empty_lines += 1
            flagged_timestamps.append({"time_sec": seg["start"], "check": "empty_line", "detail": f"seg {seg['index']} empty/punct-only"})
        slot_dur = max(0.2, seg["end"] - seg["start"])
        wps = len(words) / slot_dur
        if len(words) >= 3 and (wps > 4.8 or wps < 0.5):
            pacing_flags += 1
            flagged_timestamps.append({"time_sec": seg["start"], "check": "pacing_wps", "detail": f"seg {seg['index']} wps={wps:.2f}"})
        spk = seg.get("speaker_label", "Speaker 0")
        if spk in last_spk_db and abs(seg["dub_db"] - last_spk_db[spk]) > 10.5:
            spk_rms_jumps += 1
            flagged_timestamps.append({"time_sec": seg["start"], "check": "speaker_rms_jump", "detail": f"{spk} RMS jump >10.5 dB"})
        last_spk_db[spk] = seg["dub_db"]

    sanity_status = "FAIL" if empty_lines > 0 else ("WARN" if (pacing_flags > 0 or spk_rms_jumps > 0) else "PASS")
    checks.append(
        {
            "name": "voice_and_pacing_sanity",
            "status": sanity_status,
            "detail": f"empty={empty_lines}, pacing_flags={pacing_flags}, spk_rms_jumps={spk_rms_jumps}",
            "metrics": {"empty_lines": empty_lines, "pacing_flags": pacing_flags, "spk_rms_jumps": spk_rms_jumps},
        }
    )

    overall = "FAIL" if any(c["status"] == "FAIL" for c in checks) else ("WARN" if any(c["status"] == "WARN" for c in checks) else "PASS")
    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "overall": overall,
        "checks": checks,
        "flagged_timestamps": sorted(flagged_timestamps, key=lambda x: x["time_sec"]),
    }

    # Optional baseline comparison
    baseline_diffs: list[dict[str, Any]] = []
    if baseline_path and baseline_path.is_file():
        base = json.loads(baseline_path.read_text(encoding="utf-8"))
        base_map = {c["name"]: c for c in base.get("checks", [])}
        for c in checks:
            bc = base_map.get(c["name"])
            if bc:
                baseline_diffs.append(
                    {
                        "check": c["name"],
                        "baseline_status": bc["status"],
                        "current_status": c["status"],
                        "baseline_detail": bc["detail"],
                        "current_detail": c["detail"],
                    }
                )
        summary["baseline_comparison"] = baseline_diffs

    (run_dir / "qa_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        f"# QA Report — `{run_dir.name}` (Overall: **{overall}**)",
        "",
        "| Check | Status | Details |",
        "|---|---|---|",
    ]
    for c in checks:
        md.append(f"| `{c['name']}` | **{c['status']}** | {c['detail']} |")
    if summary["flagged_timestamps"]:
        md.extend(["", "## Flagged Timestamps for Listening", ""])
        for f in summary["flagged_timestamps"]:
            md.append(f"- `{f['time_sec']:.2f}s` (`{f['check']}`): {f['detail']}")
    if baseline_diffs:
        md.extend(["", "## Baseline Comparison", "", "| Check | Baseline | Current |", "|---|---|---|"])
        for d in baseline_diffs:
            md.append(f"| `{d['check']}` | {d['baseline_status']} | **{d['current_status']}** |")
    (run_dir / "qa_report.md").write_text("\n".join(md), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic zero-LLM QA verifier for local AI dubbing runs.")
    ap.add_argument("--run-dir", required=True, help="Output directory of the dubbing run")
    ap.add_argument("--source-video", default=None)
    ap.add_argument("--dubbed-video", default=None)
    ap.add_argument("--no-vocals", default=None)
    ap.add_argument("--vocals", default=None)
    ap.add_argument("--baseline", default=None, help="Optional previous qa_summary.json to diff against")
    args = ap.parse_args()

    res = run_qa(
        run_dir=Path(args.run_dir),
        source_video=Path(args.source_video) if args.source_video else None,
        dubbed_video=Path(args.dubbed_video) if args.dubbed_video else None,
        no_vocals_wav=Path(args.no_vocals) if args.no_vocals else None,
        vocals_wav=Path(args.vocals) if args.vocals else None,
        baseline_path=Path(args.baseline) if args.baseline else None,
    )
    print(f"QA OVERALL: {res['overall']} ({res['run_dir']})")
    for c in res["checks"]:
        print(f"  [{c['status']:4s}] {c['name']}: {c['detail']}")
    if res["flagged_timestamps"]:
        print("Flagged timestamps:")
        for f in res["flagged_timestamps"]:
            print(f"  - {f['time_sec']:.2f}s [{f['check']}] {f['detail']}")
    if "baseline_comparison" in res:
        print("Baseline comparison:")
        for d in res["baseline_comparison"]:
            print(f"  - {d['check']}: {d['baseline_status']} -> {d['current_status']}")
    return 1 if res["overall"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
