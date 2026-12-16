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
        },
        {
            "model_key": "huggingface-cache",
            "display_name": "HuggingFace Models (w2v-bert, MaskGCT)",
            "local_path": os.path.join(home, ".cache", "huggingface"),
        },
        {
            "model_key": "whisper-cache",
            "display_name": "Whisper Turbo Weights",
            "local_path": os.path.join(home, ".cache", "whisper"),
        },
        {
            "model_key": "torch-cache",
            "display_name": "Demucs (htdemucs) & Torch Hub",
            "local_path": os.path.join(home, ".cache", "torch"),
        },
    ]


# ---------------------------------------------------------------------------
# System & Local Model Provisioning Manager
# ---------------------------------------------------------------------------

class SystemManager:
    """Manages 4-phase local module provisioning and strict checkpoint verification."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.setup_proc: Optional[subprocess.Popen] = None
        self.setup_state: str = "idle"  # idle | running | completed | failed
        self.setup_phase: int = 0
        self.setup_label: str = "Idle"
        self.setup_percent: int = 0
        self.setup_detail: str = ""
        self.setup_started_at: Optional[float] = None
        self.setup_finished_at: Optional[float] = None
        self.setup_logs: deque[dict[str, Any]] = deque(maxlen=400)
        self._next_setup_log_id: int = 1

    def modules_ready(self) -> bool:
        if os.environ.get("AI_DUB_FORCE_MODULES_READY") == "1":
            return True
        if not os.path.isfile(VENV_PYTHON):
            return False
        ckpt_dir = os.path.join(INDEX_TTS_DIR, "checkpoints")
        if not os.path.isfile(os.path.join(ckpt_dir, "config.yaml")):
            return False

        required_files = [
            (os.path.join(ckpt_dir, "gpt.pth"), 1024 * 1024 * 1024),
            (os.path.join(ckpt_dir, "s2mel.pth"), 100 * 1024 * 1024),
            (os.path.join(ckpt_dir, "codec.pth"), 100 * 1024 * 1024),
            (os.path.join(ckpt_dir, "qwen0.6bemo4-merge", "model.safetensors"), 500 * 1024 * 1024),
            (os.path.join(ckpt_dir, "hf_cache", "campplus_cn_common.bin"), 10 * 1024 * 1024),
        ]
        for fpath, min_bytes in required_files:
            try:
                if not os.path.isfile(fpath) or os.path.getsize(fpath) <= min_bytes:
                    return False
            except OSError:
                return False

        # w2v-bert-2.0 weight (model.safetensors or pytorch_model.bin > 500 MB)
        w2v_dir = os.path.join(ckpt_dir, "hf_cache", "w2v-bert-2.0")
        w2v_ok = any(
            os.path.isfile(os.path.join(w2v_dir, fname))
            and os.path.getsize(os.path.join(w2v_dir, fname)) > 500 * 1024 * 1024
            for fname in ("model.safetensors", "pytorch_model.bin")
        )
        if not w2v_ok:
            return False

        # Whisper turbo weight in ~/.cache/whisper/ (> 500 MB)
        whisper_dir = os.path.join(os.path.expanduser("~"), ".cache", "whisper")
        if not os.path.isdir(whisper_dir):
            return False
        whisper_ok = any(
            os.path.isfile(os.path.join(whisper_dir, fn))
            and fn.endswith(".pt")
            and os.path.getsize(os.path.join(whisper_dir, fn)) > 500 * 1024 * 1024
            for fn in os.listdir(whisper_dir)
        )
        return whisper_ok

    def sync_model_registry(self) -> list[dict[str, Any]]:
        db = SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            items = []
            for spec in _model_specs():
                local_p = spec["local_path"]
                in_local = os.path.exists(local_p)
                loc = "local" if in_local else "missing"
                size_mb = _dir_size_mb(local_p) if in_local else 0.0

                row = db.query(ModelRegistry).filter(ModelRegistry.model_key == spec["model_key"]).first()
                if row is None:
                    row = ModelRegistry(
                        model_key=spec["model_key"],
                        display_name=spec["display_name"],
                        storage_location=loc,
                        local_path=local_p,
                        drive_path="",
                        size_mb=size_mb,
                        verified_at=now if loc != "missing" else None,
                    )
                    db.add(row)
                else:
                    row.display_name = spec["display_name"]
                    row.storage_location = loc
                    row.local_path = local_p
                    row.drive_path = ""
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
        ready = self.modules_ready()
        models = self.sync_model_registry()
        drive_mounted = os.path.isdir(DRIVE_AI_DIR)
        with self._lock:
            filtered_logs = [e for e in self.setup_logs if e["id"] > since]
            last_id = self.setup_logs[-1]["id"] if self.setup_logs else since
            elapsed = 0.0
            if self.setup_started_at is not None:
                end_t = self.setup_finished_at if self.setup_finished_at is not None else time.time()
                elapsed = round(max(0.0, end_t - self.setup_started_at), 1)
            return {
                "modules_ready": ready,
                "setup_state": self.setup_state,
                "setup_phase": self.setup_phase,
                "setup_total_phases": 4,
                "setup_label": self.setup_label,
                "setup_percent": self.setup_percent,
                "setup_detail": self.setup_detail,
                "setup_elapsed_s": elapsed,
                "setup_logs": filtered_logs,
                "last_setup_log_id": last_id,
                "models": models,
                "drive_mounted": drive_mounted,
                "drive_workspace_dir": DRIVE_AI_DIR,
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
            self.setup_detail = "Starting 4-phase local setup..."
            self.setup_started_at = time.time()
            self.setup_finished_at = None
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
                self.setup_finished_at = time.time()
                if rc == 0:
                    self.setup_state = "completed"
                    self.setup_percent = 100
                    self.setup_detail = "All AI models are ready on local disk."
                else:
                    self.setup_state = "failed"
                    self.setup_detail = f"Setup failed (exit code {rc})."
            self.sync_model_registry()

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

_GPU_INFO_CACHE: Optional[dict[str, Any]] = None


def _get_gpu_info() -> dict[str, Any]:
    global _GPU_INFO_CACHE
    if _GPU_INFO_CACHE is not None:
        return _GPU_INFO_CACHE
    info = {"cuda_available": False, "gpu": "CPU"}
    try:
        import torch

        if torch.cuda.is_available():
            info = {"cuda_available": True, "gpu": torch.cuda.get_device_name(0)}
    except Exception:
        pass
    _GPU_INFO_CACHE = info
    return info


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Lightweight unauthenticated heartbeat for Colab Runtime Connection monitor."""
    gpu_info = _get_gpu_info()
    return {
        "status": "ok",
        "gpu": gpu_info["gpu"],
        "cuda_available": gpu_info["cuda_available"],
        "modules_ready": system_manager.modules_ready(),
    }


@app.get("/api/system/status")
async def get_system_status(
    since: int = Query(-1, description="Return setup logs with id > since"),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    return system_manager.status_snapshot(since=since)


@app.post("/api/system/download-modules")
async def download_modules(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return system_manager.start_download_modules()


# ---------------------------------------------------------------------------
# Protected Studio Media, Job & Script Routes
# ---------------------------------------------------------------------------

@app.get("/api/videos")
async def list_videos(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    """Scan /content/drive/MyDrive/AI (excluding /output) for source videos."""
    if not os.path.exists(DRIVE_AI_DIR):
        return {"drive_dir": DRIVE_AI_DIR, "exists": False, "videos": []}

    skip_prefixes = {
        os.path.normpath(os.path.join(DRIVE_AI_DIR, "output")),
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
