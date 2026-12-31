"""FFmpeg video stitching service: 1280x720 padded page clips + concat demuxer."""

import asyncio
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from app.core.config import settings
from app.services import subtitle_service
from app.services.gemini_service import compute_wav_duration

_FFMPEG_LOCK: Optional[asyncio.Lock] = None
_FFMPEG_SEM: Optional[asyncio.Semaphore] = None
_FFMPEG_SEM_LIMIT: int = 0

QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "draft": {"max_long_side": 1152, "jpeg_quality": 78, "crf": "27", "preset": "ultrafast"},
    "balanced": {"max_long_side": 1440, "jpeg_quality": 88, "crf": "22", "preset": "superfast"},
    "crisp": {"max_long_side": 1920, "jpeg_quality": 95, "crf": "18", "preset": "superfast"},
    "master": {"max_long_side": 2560, "jpeg_quality": 98, "crf": "16", "preset": "superfast"},
}


def resolve_canvas_dimensions(
    page_width: float,
    page_height: float,
    framing: Optional[str] = "auto",
    local_mode: Optional[bool] = None,
) -> tuple[int, int]:
    """Automatically choose portrait or landscape canvas from PDF page dimensions."""
    use_local = settings.is_local_demo_mode if local_mode is None else bool(local_mode)
    mode = (framing or "auto").strip().lower()
    if mode == "16:9":
        return (1920, 1080) if use_local else (1280, 720)
    if page_width > 0 and page_height > page_width * 1.05:
        return (1080, 1620) if use_local else (720, 1080)
    return (1920, 1080) if use_local else (1280, 720)


def get_quality_preset(quality: Optional[str]) -> dict[str, Any]:
    key = (quality or "balanced").strip().lower()
    return QUALITY_PRESETS.get(key, QUALITY_PRESETS["balanced"])


def _get_ffmpeg_lock() -> asyncio.Lock:
    global _FFMPEG_LOCK
    if _FFMPEG_LOCK is None:
        _FFMPEG_LOCK = asyncio.Lock()
    return _FFMPEG_LOCK


def _get_ffmpeg_semaphore() -> asyncio.Semaphore:
    global _FFMPEG_SEM, _FFMPEG_SEM_LIMIT
    limit = settings.effective_ffmpeg_workers
    if _FFMPEG_SEM is None or _FFMPEG_SEM_LIMIT != limit:
        _FFMPEG_SEM = asyncio.Semaphore(limit)
        _FFMPEG_SEM_LIMIT = limit
    return _FFMPEG_SEM


def is_ffmpeg_available() -> bool:
    """Check whether ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


def _run_subprocess_sync(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    return proc.returncode, proc.stdout or ""


def _extract_ffmpeg_error(output: str, returncode: Optional[int] = None) -> str:
    """Return the actual FFmpeg failure lines rather than encoder banner noise."""
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    err_lines = [
        ln
        for ln in lines
        if any(
            tok in ln.lower()
            for tok in ("error", "invalid", "unable", "failed", "no such", "permission", "cannot", "could not", "killed", "signal")
        )
    ]
    chosen = err_lines[-4:] if err_lines else lines[-4:]
    if chosen:
        return " | ".join(chosen)[-500:]
    return f"FFmpeg exited with code {returncode} (no stderr output)" if returncode is not None else "Unknown FFmpeg error"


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
    page_image_bytes: bytes,
    wav_path: Optional[Path],
    clip_out_path: Path,
    work_dir: Path,
    silent_seconds: float = 2.0,
    subtitle_text: Optional[str] = None,
    quality: str = "crisp",
    canvas_width: int = 1280,
    canvas_height: int = 720,
) -> float:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(status_code=500, detail="ffmpeg is not installed or not on PATH.")

    q_cfg = get_quality_preset(quality)
    work_dir.mkdir(parents=True, exist_ok=True)
    clip_out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = ".png" if page_image_bytes[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
    img_path = work_dir / f"{clip_out_path.stem}_frame{ext}"
    img_path.write_bytes(page_image_bytes)

    has_subs = bool(subtitle_text and subtitle_text.strip())
    sub_band_h = max(84, int(round(canvas_height * 0.105))) if has_subs else 0
    page_box_h = max(240, canvas_height - sub_band_h)
    pad_y = "0" if has_subs else "(oh-ih)/2"
    vf = (
        f"scale={canvas_width}:{page_box_h}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={canvas_width}:{canvas_height}:(ow-iw)/2:{pad_y}:color=#0b0f17,"
        "setsar=1,format=yuv420p"
    )
    ass_path: Optional[Path] = None
    fallback_dur = compute_wav_duration(wav_path.read_bytes()) if (wav_path and wav_path.is_file()) else silent_seconds
    lead_in_sec = 0.15 if (wav_path and wav_path.is_file()) else 0.0
    tail_pad_sec = 0.25 if (wav_path and wav_path.is_file()) else 0.0
    if has_subs:
        max_chars = 32 if canvas_width < 900 else (36 if canvas_width <= 1150 else 44)
        cues = subtitle_service.build_proportional_cues(
            [{"start_sec": lead_in_sec, "end_sec": lead_in_sec + max(0.5, fallback_dur), "text": subtitle_text or ""}],
            max_chars_per_line=max_chars,
        )
        if cues:
            ass_path = work_dir / f"{clip_out_path.stem}_subs.ass"
            subtitle_service.write_ass_file(cues, ass_path, play_res_x=canvas_width, play_res_y=canvas_height)
            vf = f"{vf},{subtitle_service.ffmpeg_ass_filter(ass_path)}"

    target_fps = "4" if has_subs else "2"
    thread_arg = "2" if settings.is_local_demo_mode else "1"

    if wav_path and wav_path.is_file():
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-loop",
            "1",
            "-framerate",
            target_fps,
            "-i",
            str(img_path),
            "-i",
            str(wav_path),
            "-vf",
            vf,
            "-af",
            f"adelay={int(lead_in_sec * 1000)}|{int(lead_in_sec * 1000)},apad=pad_dur={tail_pad_sec:.2f}",
            "-t",
            f"{fallback_dur + lead_in_sec + tail_pad_sec:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            thread_arg,
            "-tune",
            "stillimage",
            "-preset",
            str(q_cfg["preset"]),
            "-crf",
            str(q_cfg["crf"]),
            "-r",
            target_fps,
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-movflags",
            "+faststart",
            "-max_muxing_queue_size",
            "512",
            str(clip_out_path),
        ]
    else:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-loop",
            "1",
            "-framerate",
            target_fps,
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
            "-af",
            f"adelay={int(lead_in_sec * 1000)}|{int(lead_in_sec * 1000)},apad=pad_dur={tail_pad_sec:.2f}",
            "-t",
            f"{fallback_dur + lead_in_sec + tail_pad_sec:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            thread_arg,
            "-tune",
            "stillimage",
            "-preset",
            str(q_cfg["preset"]),
            "-crf",
            str(q_cfg["crf"]),
            "-r",
            target_fps,
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-movflags",
            "+faststart",
            "-max_muxing_queue_size",
            "512",
            str(clip_out_path),
        ]
        fallback_dur = silent_seconds

    t0 = time.perf_counter()
    try:
        code, out = _run_subprocess_sync(cmd)
        if (code != 0 or not clip_out_path.is_file()) and thread_arg != "1":
            retry_cmd = list(cmd)
            if "-threads" in retry_cmd:
                t_idx = retry_cmd.index("-threads")
                if t_idx + 1 < len(retry_cmd):
                    retry_cmd[t_idx + 1] = "1"
            print(f"[FFMPEG] retrying clip={clip_out_path.name} with -threads 1 after exit={code}", flush=True)
            code, out = _run_subprocess_sync(retry_cmd)
    finally:
        img_path.unlink(missing_ok=True)
        if ass_path is not None:
            ass_path.unlink(missing_ok=True)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if code != 0 or not clip_out_path.is_file():
        err_msg = _extract_ffmpeg_error(out, code)
        print(f"[FFMPEG_FAIL] clip={clip_out_path.name} exit={code} err={err_msg}", flush=True)
        raise HTTPException(status_code=500, detail=f"FFmpeg clip build failed: {err_msg}")
    print(
        f"[FFMPEG] clip={clip_out_path.name} quality={quality} canvas={canvas_width}x{canvas_height} elapsed_ms={elapsed_ms} bytes={clip_out_path.stat().st_size}",
        flush=True,
    )

    dur = probe_media_duration(clip_out_path)
    return dur if dur > 0 else fallback_dur


async def build_page_clip(
    page_image_bytes: bytes,
    wav_path: Optional[Path],
    clip_out_path: Path,
    work_dir: Path,
    silent_seconds: float = 2.0,
    subtitle_text: Optional[str] = None,
    quality: str = "crisp",
    canvas_width: int = 1280,
    canvas_height: int = 720,
) -> float:
    """Render a padded MP4 clip from a page image + WAV (or silent fallback) under bounded FFmpeg concurrency."""
    async with _get_ffmpeg_semaphore():
        return await asyncio.to_thread(
            _build_page_clip_sync,
            page_image_bytes,
            wav_path,
            clip_out_path,
            work_dir,
            silent_seconds,
            subtitle_text,
            quality,
            canvas_width,
            canvas_height,
        )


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
        "-hide_banner",
        "-loglevel",
        "error",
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
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "veryfast",
            "-max_muxing_queue_size",
            "512",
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
            raise HTTPException(status_code=500, detail=f"FFmpeg video stitch failed: {_extract_ffmpeg_error(out2)}")

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    print(
        f"[FFMPEG] concat={final_mp4_path.name} clips={len(clip_paths)} elapsed_ms={elapsed_ms} bytes={final_mp4_path.stat().st_size}",
        flush=True,
    )
    return probe_media_duration(final_mp4_path)


async def concat_page_clips(clip_paths: list[Path], final_mp4_path: Path, work_dir: Path) -> float:
    """Concatenate ordered page MP4 clips into final.mp4 with +faststart under strict FFmpeg lock."""
    async with _get_ffmpeg_lock():
        return await asyncio.to_thread(_concat_page_clips_sync, clip_paths, final_mp4_path, work_dir)
