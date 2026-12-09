"""AI Video Dubbing Studio — FastAPI Backend.

Provides Drive video discovery, single-GPU-job execution with SSE progress/log
streaming, editable script JSON APIs, and HTTP Range-supported MP4 streaming.
"""

import asyncio
import glob
import json
import mimetypes
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_INDEX = REPO_ROOT / "web" / "static" / "index.html"
PIPELINE_SCRIPT = REPO_ROOT / "pipeline" / "dub_pipeline.py"

DRIVE_AI_DIR = os.environ.get("AI_DUB_DRIVE_DIR", "/content/drive/MyDrive/AI")
LOCAL_OUTPUT_DIR = os.environ.get("AI_DUB_OUTPUT_DIR", "/content/output")
WORK_BASE_DIR = os.environ.get("AI_DUB_WORK_DIR", "/content/work_temp")
VENV_PYTHON = os.environ.get("AI_DUB_PYTHON", "/content/index-tts/.venv/bin/python")

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")

app = FastAPI(title="AI Video Dubbing Studio", version="1.0.0")


# ---------------------------------------------------------------------------
# Job Manager (Single active GPU job + SSE fan-out)
# ---------------------------------------------------------------------------

class JobManager:
    """Manages a single background dubbing subprocess and SSE subscribers."""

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
        t = threading.Thread(target=self._reader_thread, args=(self.process,), daemon=True)
        t.start()
        return self.snapshot()

    def _reader_thread(self, proc: subprocess.Popen) -> None:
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

        self._append_log("Job cancelled by user.")
        self._broadcast("status", self.snapshot())
        return {"cancelled": was_running, "status": "idle"}


job_manager = JobManager()


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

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
# Helpers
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

    # Parse "bytes=start-end"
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

    chunk_size = 1024 * 1024  # 1 MB chunks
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
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, response_model=None)
async def serve_index() -> HTMLResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(content=STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/videos")
async def list_videos() -> dict[str, Any]:
    """Scan /content/drive/MyDrive/AI (excluding /output) for source videos."""
    if not os.path.exists(DRIVE_AI_DIR):
        return {"drive_dir": DRIVE_AI_DIR, "exists": False, "videos": []}

    drive_out_prefix = os.path.normpath(os.path.join(DRIVE_AI_DIR, "output"))
    results = []

    for root, dirs, files in os.walk(DRIVE_AI_DIR):
        # Skip output folder
        dirs[:] = [
            d for d in sorted(dirs)
            if os.path.normpath(os.path.join(root, d)) != drive_out_prefix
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
async def list_outputs() -> dict[str, Any]:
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
async def get_job_status(since: int = Query(-1, description="Return logs with id > since")) -> dict[str, Any]:
    return job_manager.snapshot(since=since)


@app.post("/api/jobs/start")
async def start_job(req: StartJobRequest) -> dict[str, Any]:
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
        video_path=req.video_path,
        mode=req.mode,
        script_source=req.script_source,
        extract_only=req.extract_only,
        resume_from_script=resume_path,
    )


@app.post("/api/jobs/cancel")
async def cancel_job() -> dict[str, Any]:
    return job_manager.cancel_job()


@app.get("/api/jobs/stream", response_model=None)
async def stream_job_events(request: Request) -> StreamingResponse:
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
async def get_script(video_stem: str) -> dict[str, Any]:
    script_path = os.path.join(WORK_BASE_DIR, video_stem, "editable_script.json")
    if not os.path.isfile(script_path):
        raise HTTPException(status_code=404, detail=f"Script not extracted yet for '{video_stem}'.")
    with open(script_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/script/{video_stem}")
async def save_script(video_stem: str, req: ScriptSaveRequest) -> dict[str, Any]:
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
    return {"saved": True, "script_path": script_path, "line_count": len(updated["lines"])}


@app.get("/api/media/original", response_model=None)
async def stream_original_media(
    request: Request,
    path: str = Query(..., description="Absolute path to source video"),
) -> Response:
    file_path = _safe_resolve_media(path)
    return _range_file_response(file_path, request, download=False)


@app.get("/api/media/dubbed", response_model=None)
async def stream_dubbed_media(
    request: Request,
    path: str = Query("", description="Absolute path to dubbed video"),
    video_stem: str = Query("", description="Optional video stem lookup"),
    download: bool = Query(False, description="Force attachment download"),
) -> Response:
    target = path
    if not target and video_stem:
        full_dub, preview_dub = _find_dubbed_file(video_stem)
        target = full_dub or preview_dub or ""
    file_path = _safe_resolve_media(target)
    return _range_file_response(file_path, request, download=download)
