"""Local file storage abstraction with strict path-traversal protection."""

import json
import shutil
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from fastapi import HTTPException

from app.core.config import BACKEND_ROOT, settings


def _storage_root() -> Path:
    base = Path(settings.STORAGE_DIR)
    if not base.is_absolute():
        base = BACKEND_ROOT / base
    base.mkdir(parents=True, exist_ok=True)
    return base.resolve()


def _validate_uuid(value: str, label: str) -> str:
    try:
        return str(UUID(str(value)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid {label} identifier.") from exc


def _safe_join(root: Path, *parts: str) -> Path:
    candidate = root.joinpath(*parts).resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Invalid storage path.")
    return candidate


def _project_dir(user_id: str, project_id: str) -> Path:
    uid = _validate_uuid(user_id, "user")
    pid = _validate_uuid(project_id, "project")
    root = _storage_root()
    proj_dir = _safe_join(root, "users", uid, "projects", pid)
    proj_dir.mkdir(parents=True, exist_ok=True)
    return proj_dir


def save_pdf(user_id: str, project_id: str, data: bytes) -> str:
    """Persist uploaded PDF under user/project directory and return relative storage key."""
    proj_dir = _project_dir(user_id, project_id)
    dest = _safe_join(proj_dir, "source.pdf")
    dest.write_bytes(data)
    root = _storage_root()
    return dest.relative_to(root).as_posix()


def stream_upload_to_file(
    upload_file: Any,
    dest_path: Path,
    max_bytes: int,
    too_large_msg: str,
    empty_msg: str = "Uploaded file is empty.",
    chunk_size: int = 1024 * 1024,
) -> int:
    """Stream an UploadFile to disk in chunks while enforcing size limits."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with dest_path.open("wb") as out_f:
            while True:
                chunk = upload_file.file.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(status_code=413, detail=too_large_msg)
                out_f.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail=empty_msg)
        return total
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise


def dir_size_bytes(path: Path) -> int:
    """Return total byte size of all files under a directory."""
    if not path.is_dir():
        return 0
    total = 0
    for fp in path.rglob("*"):
        if fp.is_file():
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def cleanup_pdf_scratch(user_id: str, project_id: str) -> None:
    """Remove temporary PDF work and preview directories after job completion or failure."""
    try:
        uid = _validate_uuid(user_id, "user")
        pid = _validate_uuid(project_id, "project")
        root = _storage_root()
        proj_dir = _safe_join(root, "users", uid, "projects", pid)
        for sub in ("work", "previews"):
            d = _safe_join(proj_dir, sub)
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


def cleanup_pdf_clips(user_id: str, project_id: str) -> None:
    """Remove intermediate per-page MP4 clips after final.mp4 concatenation."""
    try:
        uid = _validate_uuid(user_id, "user")
        pid = _validate_uuid(project_id, "project")
        root = _storage_root()
        clips_dir = _safe_join(root, "users", uid, "projects", pid, "clips")
        if clips_dir.is_dir():
            shutil.rmtree(clips_dir, ignore_errors=True)
    except Exception:
        pass


def cleanup_stale_temp_dirs(max_age_seconds: int = 3600) -> int:
    """Remove stale work/previews directories older than max_age_seconds on startup."""
    import time as _time

    removed = 0
    try:
        root = _storage_root()
        users_dir = root / "users"
        if not users_dir.is_dir():
            return 0
        cutoff = _time.time() - max(60, int(max_age_seconds))
        for proj_dir in users_dir.glob("*/projects/*"):
            if not proj_dir.is_dir():
                continue
            for sub in ("work", "previews"):
                d = proj_dir / sub
                if d.is_dir():
                    try:
                        if d.stat().st_mtime < cutoff:
                            shutil.rmtree(d, ignore_errors=True)
                            removed += 1
                    except OSError:
                        pass
    except Exception:
        pass
    return removed


def get_pdf_path(user_id: str, project_id: str) -> Path:
    """Resolve and verify the stored PDF path for a user's project."""
    uid = _validate_uuid(user_id, "user")
    pid = _validate_uuid(project_id, "project")
    root = _storage_root()
    path = _safe_join(root, "users", uid, "projects", pid, "source.pdf")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="PDF file not found in storage.")
    return path


def save_page_audio(
    user_id: str,
    project_id: str,
    page_number: int,
    wav_bytes: bytes,
    content_hash: Optional[str] = None,
) -> str:
    """Persist synthesized page WAV audio (and optional hash sidecar) and return relative storage key."""
    if page_number < 1:
        raise HTTPException(status_code=400, detail="Page number must be >= 1.")
    proj_dir = _project_dir(user_id, project_id)
    audio_dir = _safe_join(proj_dir, "audio")
    audio_dir.mkdir(parents=True, exist_ok=True)
    dest = _safe_join(audio_dir, f"page_{page_number:04d}.wav")
    dest.write_bytes(wav_bytes)
    if content_hash:
        hash_file = _safe_join(audio_dir, f"page_{page_number:04d}.sha256")
        hash_file.write_text(content_hash.strip(), encoding="utf-8")
    root = _storage_root()
    return dest.relative_to(root).as_posix()


def get_cached_page_audio_by_hash(
    user_id: str,
    project_id: str,
    page_number: int,
    content_hash: str,
) -> Optional[Path]:
    """Return cached page WAV path only when its .sha256 sidecar matches content_hash."""
    if page_number < 1 or not content_hash:
        return None
    try:
        uid = _validate_uuid(user_id, "user")
        pid = _validate_uuid(project_id, "project")
        root = _storage_root()
        wav_path = _safe_join(root, "users", uid, "projects", pid, "audio", f"page_{page_number:04d}.wav")
        hash_path = _safe_join(root, "users", uid, "projects", pid, "audio", f"page_{page_number:04d}.sha256")
        if wav_path.is_file() and hash_path.is_file():
            if hash_path.read_text(encoding="utf-8").strip() == content_hash.strip():
                return wav_path
    except Exception:
        pass
    return None


def get_audio_path(user_id: str, project_id: str, page_number: int) -> Path:
    """Resolve and verify cached WAV audio path for a project page."""
    if page_number < 1:
        raise HTTPException(status_code=400, detail="Page number must be >= 1.")
    uid = _validate_uuid(user_id, "user")
    pid = _validate_uuid(project_id, "project")
    root = _storage_root()
    path = _safe_join(root, "users", uid, "projects", pid, "audio", f"page_{page_number:04d}.wav")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Cached page audio not found.")
    return path


def get_page_clip_path(user_id: str, project_id: str, page_number: int, must_exist: bool = False) -> Path:
    """Resolve path for a per-page rendered MP4 clip."""
    if page_number < 1:
        raise HTTPException(status_code=400, detail="Page number must be >= 1.")
    proj_dir = _project_dir(user_id, project_id)
    clips_dir = _safe_join(proj_dir, "clips")
    clips_dir.mkdir(parents=True, exist_ok=True)
    path = _safe_join(clips_dir, f"page_{page_number:04d}.mp4")
    if must_exist and not path.is_file():
        raise HTTPException(status_code=404, detail="Page video clip not found.")
    return path


def get_final_video_path(user_id: str, project_id: str, must_exist: bool = False) -> Path:
    """Resolve path for the stitched final.mp4 video."""
    proj_dir = _project_dir(user_id, project_id)
    path = _safe_join(proj_dir, "final.mp4")
    if must_exist and not path.is_file():
        raise HTTPException(status_code=404, detail="Final video has not been generated yet.")
    return path


def get_project_work_dir(user_id: str, project_id: str) -> Path:
    """Resolve and ensure a temporary work directory for FFmpeg stitching."""
    proj_dir = _project_dir(user_id, project_id)
    work_dir = _safe_join(proj_dir, "work")
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


def get_page_preview_image_path(user_id: str, project_id: str, page_number: int) -> Path:
    """Resolve path for cached lightweight JPEG preview image."""
    if page_number < 1:
        raise HTTPException(status_code=400, detail="Page number must be >= 1.")
    proj_dir = _project_dir(user_id, project_id)
    prev_dir = _safe_join(proj_dir, "previews")
    prev_dir.mkdir(parents=True, exist_ok=True)
    return _safe_join(prev_dir, f"page_{page_number:04d}.jpg")


def get_doc_profile_path(user_id: str, project_id: str) -> Path:
    """Resolve path for cached Stage 0 document profile JSON."""
    proj_dir = _project_dir(user_id, project_id)
    return _safe_join(proj_dir, "doc_profile.json")


def save_doc_profile(user_id: str, project_id: str, profile: dict[str, Any]) -> Path:
    """Persist Stage 0 document profile to doc_profile.json."""
    path = get_doc_profile_path(user_id, project_id)
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return path


def load_doc_profile(user_id: str, project_id: str) -> Optional[dict[str, Any]]:
    """Load cached doc_profile.json if present and valid."""
    path = get_doc_profile_path(user_id, project_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def delete_project_files(user_id: str, project_id: str) -> None:
    """Remove all stored files for a project."""
    uid = _validate_uuid(user_id, "user")
    pid = _validate_uuid(project_id, "project")
    root = _storage_root()
    proj_dir = _safe_join(root, "users", uid, "projects", pid)
    if proj_dir.exists():
        shutil.rmtree(proj_dir, ignore_errors=True)


# ── Phase 5: Video Dubbing Storage Helpers ──

def save_source_video(user_id: str, project_id: str, ext: str, data: bytes) -> str:
    """Persist uploaded source video under user/project directory and return relative storage key."""
    clean_ext = ext.lstrip(".").lower()
    if clean_ext not in ("mp4", "mov", "mkv", "webm"):
        raise HTTPException(status_code=400, detail="Unsupported video extension.")
    proj_dir = _project_dir(user_id, project_id)
    dest = _safe_join(proj_dir, f"source.{clean_ext}")
    dest.write_bytes(data)
    root = _storage_root()
    return dest.relative_to(root).as_posix()


def get_source_video_path(user_id: str, project_id: str) -> Path:
    """Locate uploaded source video (source.mp4/.mov/.mkv/.webm)."""
    uid = _validate_uuid(user_id, "user")
    pid = _validate_uuid(project_id, "project")
    root = _storage_root()
    proj_dir = _safe_join(root, "users", uid, "projects", pid)
    for ext in ("mp4", "mov", "mkv", "webm"):
        cand = _safe_join(proj_dir, f"source.{ext}")
        if cand.is_file():
            return cand
    raise HTTPException(status_code=404, detail="Source video not found in storage.")


def get_video_poster_path(user_id: str, project_id: str) -> Path:
    proj_dir = _project_dir(user_id, project_id)
    return _safe_join(proj_dir, "poster.jpg")


def get_source_audio_path(user_id: str, project_id: str) -> Path:
    proj_dir = _project_dir(user_id, project_id)
    return _safe_join(proj_dir, "source_audio.wav")


def get_stt_audio_path(user_id: str, project_id: str) -> Path:
    proj_dir = _project_dir(user_id, project_id)
    return _safe_join(proj_dir, "stt_audio.wav")


def get_stems_dir(user_id: str, project_id: str) -> Path:
    proj_dir = _project_dir(user_id, project_id)
    stems = _safe_join(proj_dir, "stems")
    stems.mkdir(parents=True, exist_ok=True)
    return stems


def get_source_44k_path(user_id: str, project_id: str) -> Path:
    return _safe_join(get_stems_dir(user_id, project_id), "source_44k.wav")


def get_vocals_stem_path(user_id: str, project_id: str) -> Path:
    return _safe_join(get_stems_dir(user_id, project_id), "vocals.wav")


def get_no_vocals_stem_path(user_id: str, project_id: str) -> Path:
    return _safe_join(get_stems_dir(user_id, project_id), "no_vocals.wav")


def get_speaker_ref_path(user_id: str, project_id: str, speaker_idx: int) -> Path:
    proj_dir = _project_dir(user_id, project_id)
    spk_dir = _safe_join(proj_dir, "speakers")
    spk_dir.mkdir(parents=True, exist_ok=True)
    return _safe_join(spk_dir, f"speaker_{speaker_idx}.wav")


def get_dub_segment_audio_path(user_id: str, project_id: str, seg_idx: int) -> Path:
    proj_dir = _project_dir(user_id, project_id)
    seg_dir = _safe_join(proj_dir, "segments")
    seg_dir.mkdir(parents=True, exist_ok=True)
    return _safe_join(seg_dir, f"seg_{seg_idx:04d}.wav")


def get_final_dubbed_video_path(user_id: str, project_id: str, must_exist: bool = False) -> Path:
    proj_dir = _project_dir(user_id, project_id)
    path = _safe_join(proj_dir, "final_dubbed.mp4")
    if must_exist and not path.is_file():
        raise HTTPException(status_code=404, detail="Dubbed video has not been generated yet.")
    return path


def save_video_meta(user_id: str, project_id: str, meta: dict[str, Any]) -> Path:
    proj_dir = _project_dir(user_id, project_id)
    path = _safe_join(proj_dir, "video_meta.json")
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_video_meta(user_id: str, project_id: str) -> Optional[dict[str, Any]]:
    uid = _validate_uuid(user_id, "user")
    pid = _validate_uuid(project_id, "project")
    root = _storage_root()
    path = _safe_join(root, "users", uid, "projects", pid, "video_meta.json")
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def compute_file_sha256(path: Path) -> str:
    """Stream-compute SHA-256 hex digest of a file without loading it all into RAM."""
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_cached_script_by_hash(
    user_id: str,
    project_id: str,
    page_number: int,
    script_hash: str,
) -> Optional[dict[str, Any]]:
    """Return cached Gemini script payload for (page_number, script_hash) if present."""
    if page_number < 1 or not script_hash:
        return None
    try:
        proj_dir = _project_dir(user_id, project_id)
        cache_file = _safe_join(proj_dir, "script_cache", f"page_{page_number:04d}_{script_hash[:16]}.json")
        if cache_file.is_file():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return None


def save_cached_script_by_hash(
    user_id: str,
    project_id: str,
    page_number: int,
    script_hash: str,
    payload: dict[str, Any],
) -> None:
    """Persist Gemini script payload keyed by (page_number, script_hash)."""
    if page_number < 1 or not script_hash:
        return
    try:
        proj_dir = _project_dir(user_id, project_id)
        cache_dir = _safe_join(proj_dir, "script_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = _safe_join(cache_dir, f"page_{page_number:04d}_{script_hash[:16]}.json")
        cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def get_cached_clip_by_hash(
    user_id: str,
    project_id: str,
    page_number: int,
    clip_hash: str,
) -> Optional[Path]:
    """Return cached page MP4 clip path matching (page_number, clip_hash) if present."""
    if page_number < 1 or not clip_hash:
        return None
    try:
        proj_dir = _project_dir(user_id, project_id)
        cache_file = _safe_join(proj_dir, "clip_cache", f"page_{page_number:04d}_{clip_hash[:16]}.mp4")
        if cache_file.is_file() and cache_file.stat().st_size > 256:
            return cache_file
    except Exception:
        pass
    return None


def save_cached_clip_by_hash(
    user_id: str,
    project_id: str,
    page_number: int,
    clip_hash: str,
    clip_path: Path,
) -> None:
    """Copy a rendered page MP4 clip into persistent clip_cache for instant re-runs."""
    if page_number < 1 or not clip_hash or not clip_path.is_file():
        return
    try:
        proj_dir = _project_dir(user_id, project_id)
        cache_dir = _safe_join(proj_dir, "clip_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        dest = _safe_join(cache_dir, f"page_{page_number:04d}_{clip_hash[:16]}.mp4")
        shutil.copy2(str(clip_path), str(dest))
    except Exception:
        pass
