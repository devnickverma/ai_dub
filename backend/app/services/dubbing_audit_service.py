"""Round-trip dubbing verification & cross-check report generator (JSON, Markdown, CSV)."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional


def _norm_tokens(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s']+", " ", (text or "").lower())
    return [t for t in cleaned.split() if t]


def compute_word_similarity(ref_text: str, hyp_text: str) -> float:
    """Compute token F1 similarity in [0.0, 1.0] between adapted text and re-transcribed ASR text."""
    ref_toks = _norm_tokens(ref_text)
    hyp_toks = _norm_tokens(hyp_text)
    if not ref_toks and not hyp_toks:
        return 1.0
    if not ref_toks or not hyp_toks:
        return 0.0
    ref_counts: dict[str, int] = {}
    for t in ref_toks:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    overlap = 0
    for t in hyp_toks:
        if ref_counts.get(t, 0) > 0:
            overlap += 1
            ref_counts[t] -= 1
    prec = overlap / float(len(hyp_toks))
    rec = overlap / float(len(ref_toks))
    if prec + rec == 0.0:
        return 0.0
    return round((2.0 * prec * rec) / (prec + rec), 3)


def _assign_asr_tokens_non_overlapping(
    utterances: list[dict[str, Any]],
    redub_asr_lines: list[dict[str, Any]],
) -> dict[int, list[tuple[float, float, str]]]:
    """Assign each ASR word/segment exclusively to at most one utterance window (zero cross-boundary bleed)."""
    tokens: list[tuple[float, float, str]] = []
    for item in redub_asr_lines:
        words = item.get("words") or []
        if words:
            for w in words:
                wt = str(w.get("punctuated_word") or w.get("word") or "").strip()
                if wt:
                    ws = float(w.get("start", item.get("start", 0.0)))
                    we = float(w.get("end", max(ws + 0.05, item.get("end", ws + 0.1))))
                    tokens.append((ws, we, wt))
        else:
            txt = str(item.get("source_text") or item.get("text") or "").strip()
            if txt:
                ws = float(item.get("start", 0.0))
                we = float(item.get("end", ws + 0.2))
                tokens.append((ws, we, txt))

    assigned: dict[int, list[tuple[float, float, str]]] = {i: [] for i in range(len(utterances))}
    for ws, we, wt in tokens:
        mid = (ws + we) * 0.5
        best_idx: Optional[int] = None
        best_score = -1.0
        for idx, utt in enumerate(utterances):
            st = float(utt.get("start", 0.0))
            en = float(utt.get("end", st + 0.5))
            if ws <= en + 0.12 and we >= st - 0.12:
                ov = max(0.0, min(we, en + 0.12) - max(ws, st - 0.12))
                center_dist = abs(mid - ((st + en) * 0.5))
                in_strict = 1.0 if (st - 0.12 <= mid <= en + 0.12) else 0.0
                score = in_strict * 100.0 + ov - center_dist * 0.01
                if score > best_score:
                    best_score = score
                    best_idx = idx
        if best_idx is not None:
            assigned[best_idx].append((ws, we, wt))
    return assigned


def build_round_trip_audit_report(
    utterances: list[dict[str, Any]],
    adapted_lines: list[str],
    seg_telemetry: dict[str, dict[str, Any]],
    redub_asr_lines: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Build structured segment-by-segment cross-check report for a dubbed video."""
    rows: list[dict[str, Any]] = []
    counts = {"ok": 0, "drifted": 0, "missing_cue": 0, "low_energy": 0}
    asr_by_idx = (
        _assign_asr_tokens_non_overlapping(utterances, redub_asr_lines)
        if redub_asr_lines is not None
        else {}
    )

    for idx, utt in enumerate(utterances):
        tel = seg_telemetry.get(str(idx), {})
        st = round(float(utt.get("start", 0.0)), 3)
        en = round(float(utt.get("end", st + 0.5)), 3)
        orig_dur = round(max(0.05, en - st), 3)
        dub_dur = tel.get("dub_dur_sec")
        dur_delta = round(float(dub_dur) - orig_dur, 3) if dub_dur is not None else round(float(tel.get("timing_delta_sec") or 0.0), 3)
        en_adapted = adapted_lines[idx] if idx < len(adapted_lines) else ""

        redub_text = ""
        ts_delta = 0.0
        matched = asr_by_idx.get(idx) or []
        if matched:
            redub_text = " ".join(m[2] for m in matched).strip()
            ts_delta = round(float(matched[0][0]) - st, 3)

        sim = compute_word_similarity(en_adapted, redub_text) if redub_asr_lines is not None else None
        missing_cue = bool(tel.get("missing_cue_flag") or tel.get("empty_skipped"))
        dub_rms = tel.get("dub_rms_db_after")
        low_energy = dub_rms is not None and float(dub_rms) < -48.0

        if missing_cue:
            status = "missing_cue"
        elif low_energy:
            status = "low_energy"
        elif abs(dur_delta) > 0.75 or (sim is not None and sim < 0.45):
            status = "drifted"
        else:
            status = "ok"

        counts[status] += 1
        rows.append(
            {
                "segment_index": idx,
                "start_sec": st,
                "end_sec": en,
                "speaker_label": utt.get("speaker_label", f"Speaker {utt.get('speaker', 0)}"),
                "character_id": tel.get("character_id") or utt.get("character_id") or "",
                "demographic_bucket": tel.get("demographic_bucket") or "",
                "cast_role": tel.get("cast_role") or utt.get("cast_role") or "subordinate",
                "deepgram_seed_voice_id": tel.get("deepgram_seed_voice_id") or "",
                "seed_assignment_reason": tel.get("seed_assignment_reason") or "",
                "emo_applied": bool(tel.get("emo_applied", False)),
                "emo_source": tel.get("emo_source") or "",
                "atempo": float(tel.get("atempo") or 1.0),
                "match_source": tel.get("match_source") or "",
                "ref_source": tel.get("ref_source") or "unknown",
                "ref_hash": tel.get("ref_hash") or "",
                "ja_source_text": utt.get("source_text", ""),
                "en_adapted_text": en_adapted,
                "en_redub_asr_text": redub_text,
                "timestamp_delta_sec": ts_delta,
                "timing_delta_sec": dur_delta,
                "duration_delta_sec": dur_delta,
                "wer_or_similarity": sim,
                "status": status,
            }
        )

    return {
        "total_segments": len(rows),
        "summary": counts,
        "rows": rows,
    }


def render_audit_markdown(report: dict[str, Any]) -> str:
    """Render round-trip audit report as a Markdown table."""
    summary = report.get("summary") or {}
    lines = [
        f"# Dubbing Round-Trip Audit ({report.get('total_segments', 0)} segments)",
        "",
        (
            f"- ok: {summary.get('ok', 0)} | drifted: {summary.get('drifted', 0)} | "
            f"missing_cue: {summary.get('missing_cue', 0)} | low_energy: {summary.get('low_energy', 0)}"
        ),
        "",
        "| # | Window | Char | Bucket | Seed Voice | Seed Reason | Emo Src | Match | Tempo | Dur Delta | Sim | Status | Adapted EN |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in report.get("rows") or []:
        adapted = str(r.get("en_adapted_text") or "").replace("|", "/").replace("\n", " ")[:60]
        sim_s = f"{r['wer_or_similarity']:.2f}" if r.get("wer_or_similarity") is not None else "-"
        lines.append(
            f"| {r['segment_index']} | {r['start_sec']:.2f}–{r['end_sec']:.2f}s | {r.get('character_id') or r['speaker_label']} | "
            f"{r.get('demographic_bucket') or '-'} | `{r.get('deepgram_seed_voice_id') or '-'}` | "
            f"{r.get('seed_assignment_reason') or '-'} | {r.get('emo_source') or ('Y' if r.get('emo_applied') else 'N')} | "
            f"{r.get('match_source') or '-'} | {r.get('atempo', 1.0):.2f}x | "
            f"{r['duration_delta_sec']:+.2f}s | {sim_s} | {r['status']} | {adapted} |"
        )
    return "\n".join(lines) + "\n"


def render_audit_csv(report: dict[str, Any]) -> str:
    """Render round-trip audit report as CSV."""
    fields = [
        "segment_index",
        "start_sec",
        "end_sec",
        "speaker_label",
        "character_id",
        "demographic_bucket",
        "cast_role",
        "deepgram_seed_voice_id",
        "seed_assignment_reason",
        "emo_applied",
        "emo_source",
        "atempo",
        "match_source",
        "ref_source",
        "ref_hash",
        "ja_source_text",
        "en_adapted_text",
        "en_redub_asr_text",
        "timestamp_delta_sec",
        "timing_delta_sec",
        "duration_delta_sec",
        "wer_or_similarity",
        "status",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for r in report.get("rows") or []:
        writer.writerow({k: r.get(k, "") for k in fields})
    return buf.getvalue()


async def run_post_dub_verification_hook(
    final_video_path: Path,
    utterances: list[dict[str, Any]],
    adapted_lines: list[str],
    seg_telemetry: dict[str, dict[str, Any]],
    deepgram_key: Optional[str] = None,
    stt_fn: Optional[Callable[[Path], Awaitable[list[dict[str, Any]]]]] = None,
) -> dict[str, Any]:
    """Run optional post-dub re-transcription (graceful offline fallback) and build round-trip report."""
    redub_asr: Optional[list[dict[str, Any]]] = None
    if stt_fn is not None and final_video_path.is_file():
        try:
            redub_asr = await stt_fn(final_video_path)
        except Exception:
            redub_asr = None
    elif deepgram_key and final_video_path.is_file():
        try:
            import shutil
            import subprocess
            from app.services import dubbing_service

            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                tmp_wav = final_video_path.with_name("_redub_verify_16k.wav")
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-i",
                        str(final_video_path),
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        str(tmp_wav),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                )
                if tmp_wav.is_file():
                    redub_asr = await dubbing_service.transcribe_deepgram_nova3(
                        deepgram_key,
                        tmp_wav.read_bytes(),
                        language="en",
                    )
                    tmp_wav.unlink(missing_ok=True)
                    print(f"[AUDIT_HOOK] re-transcribed segments={len(redub_asr or [])}", flush=True)
        except Exception as exc:
            print(f"[AUDIT_HOOK] re-transcription skipped: {type(exc).__name__}: {exc}", flush=True)
            redub_asr = None

    return build_round_trip_audit_report(
        utterances=utterances,
        adapted_lines=adapted_lines,
        seg_telemetry=seg_telemetry,
        redub_asr_lines=redub_asr,
    )
