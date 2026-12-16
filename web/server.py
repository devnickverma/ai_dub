"""AI Video Dubbing Studio — FastAPI Backend.

Provides bcrypt/JWT authentication, SQLAlchemy + SQLite persistence,
dynamic 4-phase model provisioning, Google Drive storage management,
Drive video discovery, single-GPU-job execution with SSE/polling,
editable script JSON APIs, and HTTP Range-supported MP4 streaming.
"""

import asyncio
import glob
import json
import mimetypes
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from web.auth import (
    clear_session_cookie,
    create_access_token,
    get_current_user,
    hash_password,
    set_session_cookie,
    user_to_dict,
    verify_password,
)
from web.database import DRIVE_AI_DIR, SessionLocal, get_db, init_db
from web.models import DubbingJob, ModelRegistry, ScriptEntry, User

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_INDEX = REPO_ROOT / "web" / "static" / "index.html"
PIPELINE_SCRIPT = REPO_ROOT / "pipeline" / "dub_pipeline.py"
SETUP_SCRIPT = REPO_ROOT / "pipeline" / "setup_modules.py"

LOCAL_OUTPUT_DIR = os.environ.get("AI_DUB_OUTPUT_DIR", "/content/output")
WORK_BASE_DIR = os.environ.get("AI_DUB_WORK_DIR", "/content/work_temp")
VENV_PYTHON = os.environ.get("AI_DUB_PYTHON", "/content/index-tts/.venv/bin/python")
INDEX_TTS_DIR = "/content/index-tts"
DRIVE_MODELS_DIR = os.path.join(DRIVE_AI_DIR, ".models")

REQUIRED_DRIVE_GB = 12.4
MIN_DRIVE_FREE_GB_FOR_UPLOAD = 20.0
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")

app = FastAPI(title="AI Video Dubbing Studio", version="2.0.0")


@app.on_event("startup")
def _on_startup() -> None:
    init_db()
    system_manager.sync_model_registry()


# ---------------------------------------------------------------------------
# Helpers for Model Paths & Directory Sizes
# ---------------------------------------------------------------------------

def _dir_size_mb(path: str) -> float:
    if not os.path.exists(path):
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fp = os.path.join(root, fname)
            try:
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


def _model_specs() -> list[dict[str, str]]:
    home = os.path.expanduser("~")
    return [
        {
            "model_key": "index-tts-2.5",
            "display_name": "IndexTTS-2.5 Checkpoints",
            "local_path": os.path.join(INDEX_TTS_DIR, "checkpoints"),
            "drive_path": os.path.join(DRIVE_MODELS_DIR, "index-tts", "checkpoints"),
        },
        {
            "model_key": "huggingface-cache",
            "display_name": "HuggingFace Models (w2v-bert, MaskGCT)",
            "local_path": os.path.join(home, ".cache", "huggingface"),
            "drive_path": os.path.join(DRIVE_MODELS_DIR, "huggingface"),
        },
        {
            "model_key": "whisper-cache",
            "display_name": "Whisper Turbo Weights",
            "local_path": os.path.join(home, ".cache", "whisper"),
            "drive_path": os.path.join(DRIVE_MODELS_DIR, "whisper"),
        },
        {
            "model_key": "torch-cache",
            "display_name": "Demucs (htdemucs) & Torch Hub",
            "local_path": os.path.join(home, ".cache", "torch"),
            "drive_path": os.path.join(DRIVE_MODELS_DIR, "torch"),
        },
        {
            "model_key": "bigvgan-build",
            "display_name": "BigVGAN CUDA Extension Build",
            "local_path": os.path.join(home, ".cache", "torch_extensions"),
            "drive_path": os.path.join(DRIVE_MODELS_DIR, "bigvgan_build"),
        },
    ]


# ---------------------------------------------------------------------------
# System & Drive Storage Manager
# ---------------------------------------------------------------------------

class SystemManager:
    """Manages 4-phase module provisioning, Drive storage checks, and model transfers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.setup_proc: Optional[subprocess.Popen] = None
        self.setup_state: str = "idle"  # idle | running | completed | failed
        self.setup_phase: int = 0
        self.setup_label: str = "Idle"
        self.setup_percent: int = 0
        self.setup_detail: str = ""
        self.setup_logs: deque[dict[str, Any]] = deque(maxlen=400)
        self._next_setup_log_id: int = 1

        self.transfer_state: str = "idle"  # idle | uploading | linking | clearing
        self.transfer_percent: int = 0
        self.transfer_detail: str = ""
        self._drive_quota_cache: Optional[tuple[float, tuple[float, float, float, str]]] = None

    def modules_ready(self) -> bool:
        if os.environ.get("AI_DUB_FORCE_MODULES_READY") == "1":
            return True
        ckpt_cfg = os.path.join(INDEX_TTS_DIR, "checkpoints", "config.yaml")
        return os.path.isfile(VENV_PYTHON) and os.path.isfile(ckpt_cfg)

    def drive_models_cached(self) -> bool:
        ckpt_cfg = os.path.join(DRIVE_MODELS_DIR, "index-tts", "checkpoints", "config.yaml")
        return os.path.isfile(ckpt_cfg)

    @staticmethod
    def _query_drive_quota() -> tuple[float, float, float, str]:
        """Query Google Drive API storageQuota (limit - usage), falling back to shutil.disk_usage."""
        try:
            import google.auth
            from googleapiclient.discovery import build

            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.metadata.readonly"])
            service = build("drive", "v3", credentials=creds, cache_discovery=False)
            about = service.about().get(fields="storageQuota").execute()
            quota = about.get("storageQuota", {})
            if "limit" in quota and "usage" in quota:
                limit_b = int(quota["limit"])
                usage_b = int(quota["usage"])
                free_b = max(0, limit_b - usage_b)
                return (
                    round(limit_b / (1024 ** 3), 2),
                    round(usage_b / (1024 ** 3), 2),
                    round(free_b / (1024 ** 3), 2),
                    "drive_api",
                )
        except Exception:
            pass

        usage = shutil.disk_usage(DRIVE_AI_DIR)
        return (
            round(usage.total / (1024 ** 3), 2),
            round(usage.used / (1024 ** 3), 2),
            round(usage.free / (1024 ** 3), 2),
            "fuse_fallback",
        )

    def get_drive_stats(self, force_refresh: bool = False) -> dict[str, Any]:
        mounted = os.path.isdir(DRIVE_AI_DIR)
        if not mounted:
            return {
                "drive_mounted": False,
                "drive_total_gb": 0.0,
                "drive_used_gb": 0.0,
                "drive_free_gb": 0.0,
                "drive_quota_source": "unmounted",
                "required_gb": REQUIRED_DRIVE_GB,
                "can_upload_to_drive": False,
                "drive_models_cached": False,
            }
        now = time.time()
        if not force_refresh and self._drive_quota_cache and (now - self._drive_quota_cache[0]) < 30.0:
            total_gb, used_gb, free_gb, source = self._drive_quota_cache[1]
        else:
            total_gb, used_gb, free_gb, source = self._query_drive_quota()
            self._drive_quota_cache = (now, (total_gb, used_gb, free_gb, source))
        return {
            "drive_mounted": True,
            "drive_total_gb": total_gb,
            "drive_used_gb": used_gb,
            "drive_free_gb": free_gb,
            "drive_quota_source": source,
            "required_gb": REQUIRED_DRIVE_GB,
            "can_upload_to_drive": free_gb >= MIN_DRIVE_FREE_GB_FOR_UPLOAD,
            "drive_models_cached": self.drive_models_cached(),
        }

    def sync_model_registry(self) -> list[dict[str, Any]]:
        db = SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            items = []
            for spec in _model_specs():
                local_p = spec["local_path"]
                drive_p = spec["drive_path"]
                in_drive = os.path.exists(drive_p)
                in_local = os.path.exists(local_p)
                if in_drive and (os.path.islink(local_p) or not in_local):
                    loc = "drive"
                    size_mb = _dir_size_mb(drive_p)
                elif in_local:
                    loc = "local"
                    size_mb = _dir_size_mb(local_p)
                elif in_drive:
                    loc = "drive"
                    size_mb = _dir_size_mb(drive_p)
                else:
                    loc = "missing"
                    size_mb = 0.0

                row = db.query(ModelRegistry).filter(ModelRegistry.model_key == spec["model_key"]).first()
                if row is None:
                    row = ModelRegistry(
                        model_key=spec["model_key"],
                        display_name=spec["display_name"],
                        storage_location=loc,
                        local_path=local_p,
                        drive_path=drive_p,
                        size_mb=size_mb,
                        verified_at=now if loc != "missing" else None,
                    )
                    db.add(row)
                else:
                    row.display_name = spec["display_name"]
                    row.storage_location = loc
                    row.local_path = local_p
                    row.drive_path = drive_p
                    row.size_mb = size_mb
                    row.verified_at = now if loc != "missing" else None
                items.append({
                    "model_key": spec["model_key"],
                    "display_name": spec["display_name"],
                    "storage_location": loc,
                    "size_mb": size_mb,
                })
            db.commit()
            return items
        finally:
            db.close()

    def status_snapshot(self, since: int = -1) -> dict[str, Any]:
        drive_stats = self.get_drive_stats()
        ready = self.modules_ready()
        models = self.sync_model_registry()
        with self._lock:
            filtered_logs = [e for e in self.setup_logs if e["id"] > since]
            last_id = self.setup_logs[-1]["id"] if self.setup_logs else since
            return {
                "modules_ready": ready,
                "setup_state": self.setup_state,
                "setup_phase": self.setup_phase,
                "setup_total_phases": 4,
                "setup_label": self.setup_label,
                "setup_percent": self.setup_percent,
                "setup_detail": self.setup_detail,
                "setup_logs": filtered_logs,
                "last_setup_log_id": last_id,
                "models": models,
                "transfer_state": self.transfer_state,
                "transfer_percent": self.transfer_percent,
                "transfer_detail": self.transfer_detail,
                **drive_stats,
            }

    def _append_setup_log(self, line: str) -> None:
        with self._lock:
            entry = {"id": self._next_setup_log_id, "line": line}
            self._next_setup_log_id += 1
            self.setup_logs.append(entry)

    def start_download_modules(self) -> dict[str, Any]:
        with self._lock:
            if self.setup_state == "running" and self.setup_proc is not None and self.setup_proc.poll() is None:
                raise HTTPException(status_code=409, detail="Module setup is already running.")
            if not SETUP_SCRIPT.is_file():
                raise HTTPException(status_code=500, detail="setup_modules.py not found.")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            self.setup_proc = subprocess.Popen(
                [sys.executable, "-u", str(SETUP_SCRIPT)],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            self.setup_state = "running"
            self.setup_phase = 1
            self.setup_label = "System Tools & uv"
            self.setup_percent = 2
            self.setup_detail = "Starting 4-phase setup..."
            self.setup_logs.clear()

        t = threading.Thread(target=self._setup_reader, args=(self.setup_proc,), daemon=True)
        t.start()
        return self.status_snapshot()

    def _setup_reader(self, proc: subprocess.Popen) -> None:
        if proc.stdout is None:
            return
        try:
            for raw_line in iter(proc.stdout.readline, ""):
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("@@SETUP "):
                    try:
                        ev = json.loads(line[len("@@SETUP ") :].strip())
                        with self._lock:
                            self.setup_phase = int(ev.get("phase", self.setup_phase))
                            self.setup_label = str(ev.get("label", self.setup_label))
                            self.setup_percent = int(ev.get("percent", self.setup_percent))
                            self.setup_detail = str(ev.get("detail", self.setup_detail))
                    except json.JSONDecodeError:
                        self._append_setup_log(line)
                else:
                    self._append_setup_log(line)
        finally:
            rc = proc.wait()
            with self._lock:
                if rc == 0:
                    self.setup_state = "completed"
                    self.setup_percent = 100
                    self.setup_detail = "All AI models are ready."
                else:
                    self.setup_state = "failed"
                    self.setup_detail = f"Setup failed (exit code {rc})."
            self.sync_model_registry()

    def start_upload_to_drive(self) -> dict[str, Any]:
        if not self.modules_ready():
            raise HTTPException(status_code=400, detail="Download essential modules before moving to Google Drive.")
        stats = self.get_drive_stats(force_refresh=True)
        if not stats["drive_mounted"]:
            raise HTTPException(status_code=400, detail="Google Drive is not mounted.")
        if not stats["can_upload_to_drive"]:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient Google Drive space ({stats['drive_free_gb']} GB free; requires >= {MIN_DRIVE_FREE_GB_FOR_UPLOAD} GB).",
            )
        with self._lock:
            if self.transfer_state != "idle":
                raise HTTPException(status_code=409, detail="A Drive model transfer is already in progress.")
            self.transfer_state = "uploading"
            self.transfer_percent = 5
            self.transfer_detail = "Preparing Drive model cache..."

        t = threading.Thread(target=self._upload_worker, daemon=True)
        t.start()
        return self.status_snapshot()

    def _upload_worker(self) -> None:
        try:
            os.makedirs(DRIVE_MODELS_DIR, exist_ok=True)
            specs = _model_specs()
            total = len(specs)
            for idx, spec in enumerate(specs):
                local_p = spec["local_path"]
                drive_p = spec["drive_path"]
                with self._lock:
                    self.transfer_percent = int((idx / total) * 90) + 5
                    self.transfer_detail = f"Copying {spec['display_name']} to Drive..."
                if os.path.islink(local_p):
                    continue
                if os.path.exists(local_p):
                    if os.path.exists(drive_p):
                        shutil.rmtree(drive_p, ignore_errors=True)
                    shutil.copytree(local_p, drive_p, symlinks=True)
                    shutil.rmtree(local_p, ignore_errors=True)
                    os.makedirs(os.path.dirname(local_p), exist_ok=True)
                    os.symlink(drive_p, local_p)
            self.sync_model_registry()
            self._drive_quota_cache = None
        finally:
            with self._lock:
                self.transfer_state = "idle"
                self.transfer_percent = 100
                self.transfer_detail = "Models cached on Google Drive."

    def link_from_drive(self) -> dict[str, Any]:
        if not self.drive_models_cached():
            raise HTTPException(status_code=404, detail="No cached models found in Google Drive.")
        with self._lock:
            if self.setup_state == "running" and self.setup_proc is not None and self.setup_proc.poll() is None:
                raise HTTPException(status_code=409, detail="Module setup is already running.")
            if not SETUP_SCRIPT.is_file():
                raise HTTPException(status_code=500, detail="setup_modules.py not found.")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            self.setup_proc = subprocess.Popen(
                [sys.executable, "-u", str(SETUP_SCRIPT), "--link-from-drive"],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            self.setup_state = "running"
            self.setup_phase = 1
            self.setup_label = "Link Drive Models"
            self.setup_percent = 5
            self.setup_detail = "Preparing runtime & linking cached models from Drive..."
            self.setup_logs.clear()

        t = threading.Thread(target=self._setup_reader, args=(self.setup_proc,), daemon=True)
        t.start()
        return self.status_snapshot()

    def clear_drive_models(self) -> dict[str, Any]:
        with self._lock:
            self.transfer_state = "clearing"
            self.transfer_percent = 50
            self.transfer_detail = "Removing Drive model cache..."
        try:
            for spec in _model_specs():
                local_p = spec["local_path"]
                if os.path.islink(local_p):
                    os.unlink(local_p)
            if os.path.exists(DRIVE_MODELS_DIR):
                shutil.rmtree(DRIVE_MODELS_DIR, ignore_errors=True)
            self.sync_model_registry()
            self._drive_quota_cache = None
        finally:
            with self._lock:
                self.transfer_state = "idle"
                self.transfer_percent = 0
                self.transfer_detail = "Drive model cache cleared."
        return self.status_snapshot()


system_manager = SystemManager()


# ---------------------------------------------------------------------------
# Job Manager (Single active GPU job + SSE fan-out + SQLite persistence)
# ---------------------------------------------------------------------------

class JobManager:
    """Manages a single background dubbing subprocess, SSE subscribers, and DB sync."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.process: Optional[subprocess.Popen] = None
        self.status: str = "idle"  # idle | running | completed | failed | cancelled
        self.video_path: str = ""
        self.video_stem: str = ""
        self.mode: str = "preview_60s"
        self.script_source: str = "auto"
        self.extract_only: bool = False
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.return_code: Optional[int] = None
        self.output_video_path: str = ""
        self.stage_timings: dict[str, float] = {}
        self.db_job_id: Optional[int] = None
        self._cancelled_by_user: bool = False
        self._next_log_id: int = 1
        self.progress: dict[str, Any] = {
            "stage": 0,
            "total_stages": 6,
            "label": "Idle",
            "current": 0,
            "total": 0,
            "percent": 0,
            "detail": "",
        }
        self.logs: deque[dict[str, Any]] = deque(maxlen=300)
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()

    def snapshot(self, since: int = -1) -> dict[str, Any]:
        with self._lock:
            elapsed = 0.0
            if self.started_at is not None:
                end_t = self.finished_at if self.finished_at is not None else time.time()
                elapsed = round(max(0.0, end_t - self.started_at), 1)
            filtered_logs = [entry for entry in self.logs if entry["id"] > since]
            last_id = self.logs[-1]["id"] if self.logs else since
            return {
                "status": self.status,
                "video_path": self.video_path,
                "video_stem": self.video_stem,
                "mode": self.mode,
                "script_source": self.script_source,
                "extract_only": self.extract_only,
                "stage": self.progress.get("stage", 0),
                "stage_label": self.progress.get("label", "Idle"),
                "percent": self.progress.get("percent", 0),
                "current": self.progress.get("current", 0),
                "total": self.progress.get("total", 0),
                "detail": self.progress.get("detail", ""),
                "started_at": self.started_at,
                "elapsed_s": elapsed,
                "return_code": self.return_code,
                "output_video_path": self.output_video_path,
                "stage_timings": dict(self.stage_timings),
                "db_job_id": self.db_job_id,
                "progress": dict(self.progress),
                "logs": filtered_logs,
                "last_log_id": last_id,
            }

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))

    def _broadcast(self, event_type: str, data: Any) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._safe_put, q, {"event": event_type, "data": data})
            except RuntimeError:
                pass

    @staticmethod
    def _safe_put(q: asyncio.Queue, item: Any) -> None:
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            try:
                q.get_nowait()
                q.put_nowait(item)
            except Exception:
                pass

    def start_job(
        self,
        user_id: int,
        video_path: str,
        mode: str = "preview_60s",
        script_source: str = "auto",
        extract_only: bool = False,
        resume_from_script: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if self.status == "running" and self.process is not None and self.process.poll() is None:
                raise HTTPException(status_code=409, detail="A dubbing job is already running.")

            python_bin = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable
            cmd = [python_bin, "-u", str(PIPELINE_SCRIPT), "--script-source", script_source]
            if video_path:
                cmd.extend(["--input-video", video_path])
            if mode == "preview_60s":
                cmd.extend(["--test-seconds", "60"])
            if extract_only:
                cmd.append("--extract-only")
            if resume_from_script:
                cmd.extend(["--resume-from-script", resume_from_script])

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)

            popen_kwargs: dict[str, Any] = {
                "cwd": str(REPO_ROOT),
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "bufsize": 1,
                "env": env,
            }
            if os.name == "posix":
                popen_kwargs["start_new_session"] = True

            # Persist initial job row in SQLite
            db = SessionLocal()
            try:
                db_job = DubbingJob(
                    user_id=user_id,
                    video_name=Path(video_path).name if video_path else "unknown",
                    video_path=video_path,
                    mode=mode,
                    script_source=script_source,
                    status="running",
                    stage_timings_json="{}",
                    output_path="",
                )
                db.add(db_job)
                db.commit()
                db.refresh(db_job)
                db_job_id = db_job.id
            finally:
                db.close()

            self.process = subprocess.Popen(cmd, **popen_kwargs)
            self._cancelled_by_user = False
            self.status = "running"
            self.video_path = video_path
            self.video_stem = Path(video_path).stem if video_path else ""
            self.mode = mode
            self.script_source = script_source
            self.extract_only = extract_only
            self.started_at = time.time()
            self.finished_at = None
            self.return_code = None
            self.output_video_path = ""
            self.stage_timings = {}
            self.db_job_id = db_job_id
            self.logs.clear()
            self.progress = {
                "stage": 1,
                "total_stages": 6,
                "label": "Starting",
                "current": 0,
                "total": 0,
                "percent": 1,
                "detail": f"Launching pipeline ({mode}, {script_source})...",
            }

        self._broadcast("status", self.snapshot())
        t = threading.Thread(target=self._reader_thread, args=(self.process, db_job_id), daemon=True)
        t.start()
        return self.snapshot()

    def _sync_db_job_end(self, db_job_id: Optional[int], status: str, timings: dict[str, float], output_path: str, stem: str) -> None:
        if not db_job_id:
            return
        db = SessionLocal()
        try:
            row = db.query(DubbingJob).filter(DubbingJob.id == db_job_id).first()
            if row is not None:
                row.status = status
                row.stage_timings_json = json.dumps(timings)
                row.output_path = output_path
                script_file = os.path.join(WORK_BASE_DIR, stem, "editable_script.json") if stem else ""
                if script_file and os.path.isfile(script_file):
                    try:
                        doc = json.loads(Path(script_file).read_text(encoding="utf-8"))
                        db.query(ScriptEntry).filter(ScriptEntry.job_id == db_job_id).delete()
                        for line in doc.get("lines", []):
                            db.add(ScriptEntry(
                                job_id=db_job_id,
                                line_index=int(line.get("line_index", 0)),
                                speaker_id=int(line.get("speaker", 0)),
                                character_name=str(line.get("character_name", "")),
                                start_sec=float(line.get("start", 0.0)),
                                end_sec=float(line.get("end", 0.0)),
                                english_text=str(line.get("english_text", "")),
                            ))
                    except Exception:
                        pass
                db.commit()
        finally:
            db.close()

    def _reader_thread(self, proc: subprocess.Popen, db_job_id: Optional[int]) -> None:
        if proc.stdout is None:
            return
        try:
            for raw_line in iter(proc.stdout.readline, ""):
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("@@PROGRESS "):
                    json_part = line[len("@@PROGRESS ") :].strip()
                    try:
                        prog = json.loads(json_part)
                        with self._lock:
                            if self.process is proc and not self._cancelled_by_user:
                                self.progress = prog
                                if isinstance(prog.get("stage_timings"), dict):
                                    self.stage_timings = dict(prog["stage_timings"])
                        self._broadcast("progress", prog)
                    except json.JSONDecodeError:
                        self._append_log(line)
                else:
                    if "Dubbed video saved locally at:" in line:
                        out_p = line.split("Dubbed video saved locally at:", 1)[1].strip()
                        with self._lock:
                            self.output_video_path = out_p
                    elif "Auto-saved to Google Drive:" in line:
                        drive_p = line.split("Auto-saved to Google Drive:", 1)[1].strip()
                        with self._lock:
                            if not self.output_video_path or not os.path.exists(self.output_video_path):
                                self.output_video_path = drive_p
                    self._append_log(line)
        finally:
            rc = proc.wait()
            with self._lock:
                if self._cancelled_by_user or self.process is not proc:
                    return
                self.return_code = rc
                self.finished_at = time.time()
                if rc == 0:
                    self.status = "completed"
                    self.progress["percent"] = 100
                    if not self.output_video_path and self.video_stem and not self.extract_only:
                        full_dub, preview_dub = _find_dubbed_file(self.video_stem)
                        self.output_video_path = (
                            (preview_dub or full_dub or "")
                            if self.mode == "preview_60s"
                            else (full_dub or preview_dub or "")
                        )
                else:
                    self.status = "failed"
                final_status = self.status
                final_timings = dict(self.stage_timings)
                final_output = self.output_video_path
                stem = self.video_stem
            self._sync_db_job_end(db_job_id, final_status, final_timings, final_output, stem)
            self._broadcast("status", self.snapshot())

    def _append_log(self, line: str) -> None:
        with self._lock:
            entry = {"id": self._next_log_id, "line": line}
            self._next_log_id += 1
            self.logs.append(entry)
        self._broadcast("log", entry)

    def cancel_job(self) -> dict[str, Any]:
        with self._lock:
            proc = self.process
            db_job_id = self.db_job_id
            was_running = self.status == "running" and proc is not None and proc.poll() is None
            self._cancelled_by_user = True
            self.process = None
            self.status = "idle"
            self.finished_at = time.time()
            self.return_code = None
            self.stage_timings = {}
            self.progress = {
                "stage": 0,
                "total_stages": 6,
                "label": "Idle",
                "current": 0,
                "total": 0,
                "percent": 0,
                "detail": "Job cancelled by user.",
            }

        if was_running and proc is not None:
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    else:
                        proc.kill()
            except Exception as e:
                self._append_log(f"[cancel] Warning while stopping process: {e}")

        if was_running and db_job_id:
            self._sync_db_job_end(db_job_id, "cancelled", {}, "", "")

        self._append_log("Job cancelled by user.")
        self._broadcast("status", self.snapshot())
        return {"cancelled": was_running, "status": "idle"}


job_manager = JobManager()


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class LoginRequest(BaseModel):
    username_or_email: str
    password: str


class StartJobRequest(BaseModel):
    video_path: str
    mode: str = "preview_60s"  # "preview_60s" | "full"
    script_source: str = "auto"  # "auto" | "ocr" | "audio"
    extract_only: bool = False
    resume_from_script: bool = False


class ScriptLine(BaseModel):
    line_index: int
    speaker: int
    start: float
    end: float
    transcript: str = ""
    english_text: str
    character_name: str = ""
    tone_tag: str = "normal/conversational"
    rel_db: float = 0.0
    norm_intensity: float = 0.5


class ScriptSaveRequest(BaseModel):
    video_path: Optional[str] = None
    video_stem: Optional[str] = None
    test_seconds: Optional[float] = None
    used_ocr_subs: Optional[bool] = None
    lines: list[ScriptLine]


# ---------------------------------------------------------------------------
# Media Helpers
# ---------------------------------------------------------------------------

def _find_dubbed_file(stem: str) -> tuple[Optional[str], Optional[str]]:
    """Return (full_dub_path, preview_dub_path) if present locally or on Drive."""
    drive_out = os.path.join(DRIVE_AI_DIR, "output")
    full_candidates = [
        os.path.join(LOCAL_OUTPUT_DIR, f"{stem}_dub.mp4"),
        os.path.join(drive_out, f"{stem}_dub.mp4"),
    ]
    preview_candidates = [
        os.path.join(LOCAL_OUTPUT_DIR, f"{stem}_preview_60s.mp4"),
        os.path.join(drive_out, f"{stem}_preview_60s.mp4"),
    ]
    full_hit = next((p for p in full_candidates if os.path.isfile(p)), None)
    preview_hit = next((p for p in preview_candidates if os.path.isfile(p)), None)
    return full_hit, preview_hit


def _safe_resolve_media(path: str) -> Path:
    if not path:
        raise HTTPException(status_code=400, detail="Missing media path.")
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"Media file not found: {path}")
    return resolved


def _range_file_response(file_path: Path, request: Request, download: bool = False) -> Response:
    """Serve an MP4/video file with full HTTP Range (206) scrubbing support."""
    mime_type, _ = mimetypes.guess_type(str(file_path))
    media_type = mime_type or "video/mp4"
    file_size = file_path.stat().st_size

    headers = {"Accept-Ranges": "bytes"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{file_path.name}"'

    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            headers=headers,
        )

    try:
        unit, rng = range_header.strip().split("=", 1)
        if unit.lower() != "bytes":
            raise ValueError("Unsupported unit")
        start_str, end_str = rng.split("-", 1)
        if start_str == "":
            suffix_len = int(end_str)
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1
        end = min(end, file_size - 1)
        if start < 0 or start > end or start >= file_size:
            raise ValueError("Invalid byte range")
    except Exception:
        raise HTTPException(
            status_code=416,
            detail="Requested Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    chunk_size = 1024 * 1024
    content_length = (end - start) + 1

    def iter_bytes():
        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = content_length
            while remaining > 0:
                data = f.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
    headers["Content-Length"] = str(content_length)
    return StreamingResponse(
        iter_bytes(),
        status_code=206,
        media_type=media_type,
        headers=headers,
    )


# ---------------------------------------------------------------------------
# Public Routes (Landing Page + Auth)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, response_model=None)
async def serve_index() -> HTMLResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(content=STATIC_INDEX.read_text(encoding="utf-8"))


@app.post("/api/auth/register")
async def auth_register(req: RegisterRequest, response: Response, db: Session = Depends(get_db)) -> dict[str, Any]:
    username = req.username.strip()
    email = req.email.strip().lower()
    if len(username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters.")
    if "@" not in email or "." not in email:
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=409, detail="Username is already taken.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email is already registered.")

    is_first = db.query(User).count() == 0
    user = User(
        username=username,
        email=email,
        password_hash=hash_password(req.password),
        role="owner" if is_first else "member",
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user)
    set_session_cookie(response, token)
    return {"user": user_to_dict(user)}


@app.post("/api/auth/login")
async def auth_login(req: LoginRequest, response: Response, db: Session = Depends(get_db)) -> dict[str, Any]:
    ident = req.username_or_email.strip()
    user = db.query(User).filter((User.username == ident) | (User.email == ident.lower())).first()
    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")

    token = create_access_token(user)
    set_session_cookie(response, token)
    return {"user": user_to_dict(user)}


@app.post("/api/auth/demo-login")
async def auth_demo_login(response: Response, db: Session = Depends(get_db)) -> dict[str, Any]:
    user = db.query(User).filter(User.username == "demo_evaluator").first()
    if user is None:
        user = User(
            username="demo_evaluator",
            email="demo@aidub.local",
            password_hash=hash_password("demo_evaluator_2026"),
            role="member",
        )
        db.add(user)
        db.commit()
        db.refresh(user)

    token = create_access_token(user)
    set_session_cookie(response, token)
    return {"user": user_to_dict(user)}


@app.post("/api/auth/logout")
async def auth_logout(response: Response) -> dict[str, Any]:
    clear_session_cookie(response)
    return {"logged_out": True}


@app.get("/api/auth/me")
async def auth_me(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return {"user": user_to_dict(current_user)}


# ---------------------------------------------------------------------------
# Protected System & Google Drive Storage Routes
# ---------------------------------------------------------------------------

@app.get("/api/system/status")
async def get_system_status(
    since: int = Query(-1, description="Return setup logs with id > since"),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    return system_manager.status_snapshot(since=since)


@app.post("/api/system/download-modules")
async def download_modules(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return system_manager.start_download_modules()


@app.post("/api/system/drive-models/upload")
async def upload_models_to_drive(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return system_manager.start_upload_to_drive()


@app.post("/api/system/drive-models/link")
async def link_models_from_drive(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return system_manager.link_from_drive()


@app.delete("/api/system/drive-models")
async def delete_drive_models(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return system_manager.clear_drive_models()


# ---------------------------------------------------------------------------
# Protected Studio Media, Job & Script Routes
# ---------------------------------------------------------------------------

@app.get("/api/videos")
async def list_videos(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    """Scan /content/drive/MyDrive/AI (excluding /output and /.models) for source videos."""
    if not os.path.exists(DRIVE_AI_DIR):
        return {"drive_dir": DRIVE_AI_DIR, "exists": False, "videos": []}

    skip_prefixes = {
        os.path.normpath(os.path.join(DRIVE_AI_DIR, "output")),
        os.path.normpath(os.path.join(DRIVE_AI_DIR, ".models")),
    }
    results = []

    for root, dirs, files in os.walk(DRIVE_AI_DIR):
        dirs[:] = [
            d for d in sorted(dirs)
            if os.path.normpath(os.path.join(root, d)) not in skip_prefixes and not d.startswith(".")
        ]
        for fname in sorted(files):
            if not fname.lower().endswith(VIDEO_EXTS):
                continue
            full_path = os.path.join(root, fname)
            rel_path = os.path.relpath(full_path, DRIVE_AI_DIR).replace("\\", "/")
            stem = Path(fname).stem
            size_mb = round(os.path.getsize(full_path) / (1024 * 1024), 2)
            full_dub, preview_dub = _find_dubbed_file(stem)
            script_path = os.path.join(WORK_BASE_DIR, stem, "editable_script.json")

            results.append(
                {
                    "filename": fname,
                    "relative_path": rel_path,
                    "full_path": full_path,
                    "video_stem": stem,
                    "size_mb": size_mb,
                    "dubbed_exists": bool(full_dub or preview_dub),
                    "dubbed_path": full_dub or preview_dub or "",
                    "full_dub_path": full_dub or "",
                    "preview_dub_path": preview_dub or "",
                    "script_exists": os.path.isfile(script_path),
                }
            )

    return {"drive_dir": DRIVE_AI_DIR, "exists": True, "videos": results}


@app.get("/api/outputs")
async def list_outputs(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    """List completed dubs in /content/output and /content/drive/MyDrive/AI/output."""
    outputs = []
    seen_names: set[str] = set()
    dirs_to_scan = [
        ("local", LOCAL_OUTPUT_DIR),
        ("drive", os.path.join(DRIVE_AI_DIR, "output")),
    ]
    for location, d in dirs_to_scan:
        if not os.path.exists(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.mp4")), key=os.path.getmtime, reverse=True):
            fname = os.path.basename(p)
            outputs.append(
                {
                    "filename": fname,
                    "path": p,
                    "location": location,
                    "size_mb": round(os.path.getsize(p) / (1024 * 1024), 2),
                    "modified": os.path.getmtime(p),
                    "primary": fname not in seen_names,
                }
            )
            seen_names.add(fname)
    return {"outputs": outputs}


@app.get("/api/jobs/status")
async def get_job_status(
    since: int = Query(-1, description="Return logs with id > since"),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    return job_manager.snapshot(since=since)


@app.get("/api/jobs/history")
async def get_job_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    rows = (
        db.query(DubbingJob)
        .filter(DubbingJob.user_id == current_user.id)
        .order_by(DubbingJob.created_at.desc())
        .limit(30)
        .all()
    )
    history = []
    for r in rows:
        try:
            timings = json.loads(r.stage_timings_json or "{}")
        except Exception:
            timings = {}
        history.append({
            "id": r.id,
            "video_name": r.video_name,
            "video_path": r.video_path,
            "mode": r.mode,
            "script_source": r.script_source,
            "status": r.status,
            "stage_timings": timings,
            "output_path": r.output_path,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        })
    return {"jobs": history}


@app.post("/api/jobs/start")
async def start_job(
    req: StartJobRequest,
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    if not system_manager.modules_ready():
        raise HTTPException(
            status_code=400,
            detail="Essential AI models are not installed yet. Download or link models first.",
        )
    if req.mode not in ("preview_60s", "full"):
        raise HTTPException(status_code=400, detail="mode must be 'preview_60s' or 'full'")
    if req.script_source not in ("auto", "ocr", "audio"):
        raise HTTPException(status_code=400, detail="script_source must be 'auto', 'ocr', or 'audio'")

    resume_path = ""
    if req.resume_from_script:
        stem = Path(req.video_path).stem
        candidate = os.path.join(WORK_BASE_DIR, stem, "editable_script.json")
        if not os.path.isfile(candidate):
            raise HTTPException(status_code=404, detail=f"Editable script not found for {stem}")
        resume_path = candidate

    return job_manager.start_job(
        user_id=current_user.id,
        video_path=req.video_path,
        mode=req.mode,
        script_source=req.script_source,
        extract_only=req.extract_only,
        resume_from_script=resume_path,
    )


@app.post("/api/jobs/cancel")
async def cancel_job(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return job_manager.cancel_job()


@app.get("/api/jobs/stream", response_model=None)
async def stream_job_events(
    request: Request,
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Server-Sent Events endpoint streaming live progress and logs."""
    loop = asyncio.get_running_loop()
    q = job_manager.subscribe(loop)

    async def event_generator():
        try:
            init_snap = job_manager.snapshot()
            yield f"event: status\ndata: {json.dumps(init_snap, ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=10.0)
                    ev = msg["event"]
                    payload = json.dumps(msg["data"], ensure_ascii=False)
                    yield f"event: {ev}\ndata: {payload}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            job_manager.unsubscribe(loop, q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/script/{video_stem}")
async def get_script(
    video_stem: str,
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    script_path = os.path.join(WORK_BASE_DIR, video_stem, "editable_script.json")
    if not os.path.isfile(script_path):
        raise HTTPException(status_code=404, detail=f"Script not extracted yet for '{video_stem}'.")
    with open(script_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/script/{video_stem}")
async def save_script(
    video_stem: str,
    req: ScriptSaveRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    work_dir = os.path.join(WORK_BASE_DIR, video_stem)
    os.makedirs(work_dir, exist_ok=True)
    script_path = os.path.join(work_dir, "editable_script.json")

    existing: dict[str, Any] = {}
    if os.path.isfile(script_path):
        with open(script_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    updated = {
        "video_path": req.video_path or existing.get("video_path", ""),
        "video_stem": req.video_stem or existing.get("video_stem", video_stem),
        "test_seconds": req.test_seconds if req.test_seconds is not None else existing.get("test_seconds", 0.0),
        "used_ocr_subs": req.used_ocr_subs if req.used_ocr_subs is not None else existing.get("used_ocr_subs", True),
        "lines": [line.model_dump() for line in req.lines],
    }
    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2, ensure_ascii=False)

    # Also persist script edits to latest matching DubbingJob in SQLite
    latest_job = (
        db.query(DubbingJob)
        .filter(DubbingJob.user_id == current_user.id, DubbingJob.video_path == updated["video_path"])
        .order_by(DubbingJob.created_at.desc())
        .first()
    )
    if latest_job is not None:
        db.query(ScriptEntry).filter(ScriptEntry.job_id == latest_job.id).delete()
        for line in req.lines:
            db.add(ScriptEntry(
                job_id=latest_job.id,
                line_index=line.line_index,
                speaker_id=line.speaker,
                character_name=line.character_name,
                start_sec=line.start,
                end_sec=line.end,
                english_text=line.english_text,
            ))
        db.commit()

    return {"saved": True, "script_path": script_path, "line_count": len(updated["lines"])}


@app.get("/api/media/original", response_model=None)
async def stream_original_media(
    request: Request,
    path: str = Query(..., description="Absolute path to source video"),
    current_user: User = Depends(get_current_user),
) -> Response:
    file_path = _safe_resolve_media(path)
    return _range_file_response(file_path, request, download=False)


@app.get("/api/media/dubbed", response_model=None)
async def stream_dubbed_media(
    request: Request,
    path: str = Query("", description="Absolute path to dubbed video"),
    video_stem: str = Query("", description="Optional video stem lookup"),
    download: bool = Query(False, description="Force attachment download"),
    current_user: User = Depends(get_current_user),
) -> Response:
    target = path
    if not target and video_stem:
        full_dub, preview_dub = _find_dubbed_file(video_stem)
        target = full_dub or preview_dub or ""
    file_path = _safe_resolve_media(target)
    return _range_file_response(file_path, request, download=download)
