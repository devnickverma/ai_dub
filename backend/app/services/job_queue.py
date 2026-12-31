"""Shared thread-safe FIFO background job queue with cooperative cancellation and dynamic ETA."""

from __future__ import annotations

import asyncio
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Optional

from app.core.database import sanitize_db_text

JobType = Literal["pdf", "video"]
QueueState = Literal["pending", "processing", "completed", "cancelled", "failed"]


class JobCancelledError(Exception):
    """Raised when a running job is cancelled by user request."""


@dataclass
class QueuedJobEntry:
    project_id: str
    job_type: JobType
    initial_eta_seconds: int
    coro_factory: Callable[[QueuedJobEntry], Awaitable[None]]
    on_cancel_cb: Optional[Callable[[], None]] = None
    status: QueueState = "pending"
    progress_pct: int = 0
    stage_label: str = "Waiting in queue..."
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    eta_seconds: Optional[int] = None
    error: Optional[str] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    active_procs: set[subprocess.Popen[Any]] = field(default_factory=set)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelledError("Generation stopped by user.")

    def register_proc(self, proc: subprocess.Popen[Any]) -> None:
        self.active_procs.add(proc)

    def unregister_proc(self, proc: subprocess.Popen[Any]) -> None:
        self.active_procs.discard(proc)

    def terminate_procs(self) -> None:
        for proc in list(self.active_procs):
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass


def estimate_initial_eta(job_type: JobType, units: float, mode: str = "") -> int:
    """Estimate initial duration in seconds from video length or PDF page count."""
    if job_type == "pdf":
        pages = max(1, int(units))
        return max(12, pages * 8 + 10)
    dur = max(5.0, float(units))
    if mode == "colab_indextts":
        return max(18, int(dur * 1.4 + 25))
    return max(15, int(dur * 1.2 + 20))


class SharedJobQueue:
    """Single-concurrency FIFO queue shared across PDF and Video generation jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: deque[QueuedJobEntry] = deque()
        self._entries: dict[str, QueuedJobEntry] = {}
        self._active: Optional[QueuedJobEntry] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._worker_running = False

    def enqueue(
        self,
        project_id: str,
        job_type: JobType,
        initial_eta_seconds: int,
        coro_factory: Callable[[QueuedJobEntry], Awaitable[None]],
        on_cancel_cb: Optional[Callable[[], None]] = None,
    ) -> QueuedJobEntry:
        with self._lock:
            existing = self._entries.get(project_id)
            if existing and existing.status in ("pending", "processing"):
                return existing

            entry = QueuedJobEntry(
                project_id=project_id,
                job_type=job_type,
                initial_eta_seconds=max(5, int(initial_eta_seconds)),
                eta_seconds=max(5, int(initial_eta_seconds)),
                coro_factory=coro_factory,
                on_cancel_cb=on_cancel_cb,
            )
            self._entries[project_id] = entry
            self._pending.append(entry)
            should_start = not self._worker_running
            if should_start:
                self._worker_running = True

        if should_start:
            try:
                loop = asyncio.get_running_loop()
                self._loop = loop
                loop.create_task(self._drain_loop())
            except RuntimeError:
                pass
        return entry

    async def _drain_loop(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._active = None
                    self._worker_running = False
                    return
                entry = self._pending.popleft()
                if entry.status == "cancelled" or entry.cancel_event.is_set():
                    entry.status = "cancelled"
                    entry.stage_label = "Stopped"
                    entry.eta_seconds = 0
                    continue
                entry.status = "processing"
                entry.started_at = time.time()
                entry.stage_label = "Preparing..."
                entry.eta_seconds = entry.initial_eta_seconds
                self._active = entry

            try:
                await entry.coro_factory(entry)
                with self._lock:
                    if entry.cancel_event.is_set():
                        entry.status = "cancelled"
                        entry.stage_label = "Stopped"
                        entry.eta_seconds = 0
                    elif entry.status == "processing":
                        entry.status = "completed"
                        entry.progress_pct = 100
                        entry.stage_label = "Ready"
                        entry.eta_seconds = 0
            except JobCancelledError:
                with self._lock:
                    entry.status = "cancelled"
                    entry.stage_label = "Stopped"
                    entry.eta_seconds = 0
                if entry.on_cancel_cb:
                    try:
                        entry.on_cancel_cb()
                    except Exception:
                        pass
            except Exception as exc:
                with self._lock:
                    if entry.cancel_event.is_set():
                        entry.status = "cancelled"
                        entry.stage_label = "Stopped"
                        entry.eta_seconds = 0
                    else:
                        entry.status = "failed"
                        entry.error = sanitize_db_text(str(exc))
                        entry.eta_seconds = 0
            finally:
                with self._lock:
                    if self._active is entry:
                        self._active = None

    def update_progress(
        self,
        project_id: str,
        progress_pct: int,
        stage_label: str,
        eta_seconds: Optional[int] = None,
    ) -> None:
        with self._lock:
            entry = self._entries.get(project_id)
            if not entry or entry.status != "processing":
                return
            pct = max(0, min(99, int(progress_pct)))
            entry.progress_pct = pct
            entry.stage_label = sanitize_db_text(stage_label)
            if eta_seconds is not None:
                entry.eta_seconds = max(1, int(eta_seconds))
            elif entry.started_at and pct >= 8:
                elapsed = max(1.0, time.time() - entry.started_at)
                est_total = elapsed * (100.0 / pct)
                remaining = max(5, int(round(est_total - elapsed)))
                # Blend with initial estimate early on so ETA doesn't spike wildly
                if pct < 25:
                    init_rem = max(5, int(entry.initial_eta_seconds * (1.0 - pct / 100.0)))
                    remaining = max(5, int(round(0.5 * remaining + 0.5 * init_rem)))
                entry.eta_seconds = remaining

    def cancel(self, project_id: str) -> str:
        with self._lock:
            entry = self._entries.get(project_id)
            if not entry:
                return "not_found"
            if entry.status == "pending":
                entry.cancel_event.set()
                entry.status = "cancelled"
                entry.stage_label = "Stopped"
                entry.eta_seconds = 0
                try:
                    self._pending.remove(entry)
                except ValueError:
                    pass
                if entry.on_cancel_cb:
                    try:
                        entry.on_cancel_cb()
                    except Exception:
                        pass
                return "cancelled"
            if entry.status == "processing":
                entry.cancel_event.set()
                entry.stage_label = "Stopping..."
                entry.terminate_procs()
                return "cancelling"
            return entry.status

    def get_status(self, project_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(project_id)
            if not entry:
                return None
            q_pos: Optional[int] = None
            if entry.status == "pending":
                for idx, item in enumerate(self._pending, start=1):
                    if item.project_id == project_id:
                        q_pos = idx + (1 if self._active is not None else 0)
                        break
            return {
                "status": entry.status,
                "queue_position": q_pos,
                "progress_pct": entry.progress_pct,
                "stage_label": entry.stage_label,
                "started_at": entry.started_at,
                "eta_seconds": entry.eta_seconds,
                "error": entry.error,
            }


job_queue = SharedJobQueue()
