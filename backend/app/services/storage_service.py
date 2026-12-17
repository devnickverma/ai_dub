"""Local file storage abstraction with strict path-traversal protection."""

import shutil
from pathlib import Path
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


def get_pdf_path(user_id: str, project_id: str) -> Path:
    """Resolve and verify the stored PDF path for a user's project."""
    uid = _validate_uuid(user_id, "user")
    pid = _validate_uuid(project_id, "project")
    root = _storage_root()
    path = _safe_join(root, "users", uid, "projects", pid, "source.pdf")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="PDF file not found in storage.")
    return path


def save_page_audio(user_id: str, project_id: str, page_number: int, wav_bytes: bytes) -> str:
    """Persist synthesized page WAV audio and return relative storage key."""
    if page_number < 1:
        raise HTTPException(status_code=400, detail="Page number must be >= 1.")
    proj_dir = _project_dir(user_id, project_id)
    audio_dir = _safe_join(proj_dir, "audio")
    audio_dir.mkdir(parents=True, exist_ok=True)
    dest = _safe_join(audio_dir, f"page_{page_number:04d}.wav")
    dest.write_bytes(wav_bytes)
    root = _storage_root()
    return dest.relative_to(root).as_posix()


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


def delete_project_files(user_id: str, project_id: str) -> None:
    """Remove all stored files for a project."""
    uid = _validate_uuid(user_id, "user")
    pid = _validate_uuid(project_id, "project")
    root = _storage_root()
    proj_dir = _safe_join(root, "users", uid, "projects", pid)
    if proj_dir.exists():
        shutil.rmtree(proj_dir, ignore_errors=True)
