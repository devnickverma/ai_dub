"""FFmpeg video stitching service: 1280x720 padded page clips + concat demuxer."""

import asyncio
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional

from fastapi import HTTPException

from app.services import subtitle_service
from app.services.gemini_service import compute_wav_duration


def is_ffmpeg_available() -> bool:
    """Check whether ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


def _run_subprocess_sync(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, proc.stdout or ""


def probe_media_duration(media_path: Path) -> float:
    """Return media duration in seconds via ffprobe, or 0.0 if unavailable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not media_path.is_file():
        return 0.0
    code, out = _run_subprocess_sync(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
    )
    if code == 0:
        try:
            return round(float(out.strip()), 3)
        except ValueError:
            pass
    return 0.0


def _build_page_clip_sync(
    page_jpeg: bytes,
    wav_path: Optional[Path],
    clip_out_path: Path,
    work_dir: Path,
    silent_seconds: float = 2.0,
    subtitle_text: Optional[str] = None,
) -> float:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(status_code=500, detail="ffmpeg is not installed or not on PATH.")

    work_dir.mkdir(parents=True, exist_ok=True)
    clip_out_path.parent.mkdir(parents=True, exist_ok=True)
    img_path = work_dir / f"{clip_out_path.stem}_frame.jpg"
    img_path.write_bytes(page_jpeg)

    vf = (
        "scale=1280:720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=#0b0f17,"
        "setsar=1,format=yuv420p"
    )
    ass_path: Optional[Path] = None
    fallback_dur = compute_wav_duration(wav_path.read_bytes()) if (wav_path and wav_path.is_file()) else silent_seconds
    if subtitle_text and subtitle_text.strip():
        cues = subtitle_service.build_proportional_cues(
            [{"start_sec": 0.0, "end_sec": max(0.5, fallback_dur), "text": subtitle_text}],
            max_chars_per_line=42,
        )
        if cues:
            ass_path = work_dir / f"{clip_out_path.stem}_subs.ass"
            subtitle_service.write_ass_file(cues, ass_path, play_res_x=1280, play_res_y=720)
            vf = f"{vf},{subtitle_service.ffmpeg_ass_filter(ass_path)}"

    if wav_path and wav_path.is_file():
        cmd = [
            ffmpeg,
            "-y",
            "-loop",
            "1",
            "-framerate",
            "2",
            "-i",
            str(img_path),
            "-i",
            str(wav_path),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-tune",
            "stillimage",
            "-preset",
            "veryfast",
            "-r",
            "24",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-shortest",
            str(clip_out_path),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-loop",
            "1",
            "-framerate",
            "2",
            "-i",
            str(img_path),
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=mono:sample_rate=24000",
            "-t",
            str(silent_seconds),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-tune",
            "stillimage",
            "-preset",
            "veryfast",
            "-r",
            "24",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-shortest",
            str(clip_out_path),
        ]
        fallback_dur = silent_seconds

    t0 = time.perf_counter()
    code, out = _run_subprocess_sync(cmd)
    if ass_path is not None:
        ass_path.unlink(missing_ok=True)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if code != 0 or not clip_out_path.is_file():
        raise HTTPException(status_code=500, detail=f"FFmpeg clip build failed: {out[-400:]}")
    print(
        f"[FFMPEG] clip={clip_out_path.name} elapsed_ms={elapsed_ms} bytes={clip_out_path.stat().st_size}",
        flush=True,
    )

    dur = probe_media_duration(clip_out_path)
    return dur if dur > 0 else fallback_dur


async def build_page_clip(
    page_jpeg: bytes,
    wav_path: Optional[Path],
    clip_out_path: Path,
    work_dir: Path,
    silent_seconds: float = 2.0,
    subtitle_text: Optional[str] = None,
) -> float:
    """Render a 1280x720 padded MP4 clip from a page JPEG + WAV (or silent fallback)."""
    return await asyncio.to_thread(_build_page_clip_sync, page_jpeg, wav_path, clip_out_path, work_dir, silent_seconds, subtitle_text)


def _concat_page_clips_sync(clip_paths: list[Path], final_mp4_path: Path, work_dir: Path) -> float:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(status_code=500, detail="ffmpeg is not installed or not on PATH.")
    if not clip_paths:
        raise HTTPException(status_code=400, detail="No page clips available to stitch.")

    work_dir.mkdir(parents=True, exist_ok=True)
    final_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    list_file = work_dir / "concat_list.txt"
    lines = []
    for p in clip_paths:
        escaped = p.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_file.write_text("\n".join(lines), encoding="utf-8")

    cmd_copy = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(final_mp4_path),
    ]
    t0 = time.perf_counter()
    code, out = _run_subprocess_sync(cmd_copy)
    if code != 0 or not final_mp4_path.is_file():
        # Re-encode fallback if stream copy fails
        cmd_reenc = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(final_mp4_path),
        ]
        code2, out2 = _run_subprocess_sync(cmd_reenc)
        if code2 != 0 or not final_mp4_path.is_file():
            raise HTTPException(status_code=500, detail=f"FFmpeg video stitch failed: {out2[-400:]}")

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    print(
        f"[FFMPEG] concat={final_mp4_path.name} clips={len(clip_paths)} elapsed_ms={elapsed_ms} bytes={final_mp4_path.stat().st_size}",
        flush=True,
    )
    return probe_media_duration(final_mp4_path)


async def concat_page_clips(clip_paths: list[Path], final_mp4_path: Path, work_dir: Path) -> float:
    """Concatenate ordered page MP4 clips into final.mp4 with +faststart."""
    return await asyncio.to_thread(_concat_page_clips_sync, clip_paths, final_mp4_path, work_dir)
