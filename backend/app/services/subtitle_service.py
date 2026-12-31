"""Synced 2-line max subtitle generator (.ass burn-in + .vtt web captions) for PDF & Video."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

_PAUSE_STRIP_RE = re.compile(r"\{[^{}]*\}")


def clean_subtitle_text(text: str) -> str:
    txt = _PAUSE_STRIP_RE.sub(" ", text or "")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def wrap_two_lines(text: str, max_chars_per_line: int = 40) -> list[str]:
    """Wrap text into sequential cue strings, each having at most 2 lines of <= max_chars_per_line."""
    clean = clean_subtitle_text(text)
    if not clean:
        return []
    lines = textwrap.wrap(clean, width=max_chars_per_line, break_long_words=True, break_on_hyphens=True)
    if not lines:
        return []
    cues: list[str] = []
    for i in range(0, len(lines), 2):
        pair = lines[i : i + 2]
        cues.append("\n".join(pair))
    return cues


def build_proportional_cues(
    items: list[dict[str, Any]],
    *,
    max_chars_per_line: int = 40,
) -> list[dict[str, Any]]:
    """
    Build timed 2-line max cues from items with {"start_sec", "end_sec", "text"}.
    Distributes each item's time window proportionally across its 2-line chunks.
    """
    cues: list[dict[str, Any]] = []
    for item in items:
        st = max(0.0, float(item.get("start_sec", 0.0)))
        en = max(st + 0.2, float(item.get("end_sec", st + 1.0)))
        chunks = wrap_two_lines(str(item.get("text") or ""), max_chars_per_line=max_chars_per_line)
        if not chunks:
            continue
        total_chars = sum(max(1, len(c.replace("\n", ""))) for c in chunks)
        dur = en - st
        cursor = st
        for idx, chunk in enumerate(chunks):
            frac = max(1, len(chunk.replace("\n", ""))) / float(total_chars)
            c_end = en if idx == len(chunks) - 1 else min(en, cursor + max(0.25, dur * frac))
            if c_end <= cursor:
                c_end = cursor + 0.2
            cues.append({"start_sec": round(cursor, 3), "end_sec": round(c_end, 3), "text": chunk})
            cursor = c_end
    return cues


def _fmt_ass_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _fmt_vtt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def write_ass_file(
    cues: list[dict[str, Any]],
    out_path: Path,
    play_res_x: int = 1280,
    play_res_y: int = 720,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fontsize = max(22, min(44, int(round(min(play_res_x * 0.038, play_res_y * 0.030)))))
    margin_h = max(48, int(round(play_res_x * 0.06)))
    margin_v = max(24, int(round(play_res_y * 0.036)))
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        "WrapStyle: 1\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{fontsize},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        f"1,0,0,0,100,100,0,0,1,2.5,1.2,2,{margin_h},{margin_h},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for c in cues:
        txt = str(c["text"]).replace("\r", "").replace("\n", "\\N")
        lines.append(f"Dialogue: 0,{_fmt_ass_ts(c['start_sec'])},{_fmt_ass_ts(c['end_sec'])},Default,,0,0,0,,{txt}\n")
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


def write_vtt_file(cues: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["WEBVTT\n\n"]
    for c in cues:
        lines.append(f"{_fmt_vtt_ts(c['start_sec'])} --> {_fmt_vtt_ts(c['end_sec'])}\n{c['text']}\n\n")
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


def ffmpeg_ass_filter(ass_path: Path) -> str:
    """Return FFmpeg-safe ass=filename='...' filter string for Windows and POSIX paths."""
    raw = str(ass_path.resolve()).replace("\\", "/")
    escaped = (
        raw.replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
    )
    return f"ass=filename='{escaped}'"
