"""Tests for HTTP RemoteProtocolError retries, shared FIFO queue + cancel, scratch cleanup, and PDF zero-skip."""

import asyncio
import base64
import io
import os
import sys
import uuid
import wave
from pathlib import Path

import httpx
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ["MASTER_ENCRYPTION_KEY"] = base64.b64encode(os.urandom(32)).decode("ascii")
os.environ["JWT_SECRET"] = "test-jwt-secret-queue"
os.environ["SKIP_STARTUP_SCHEMA_SYNC"] = "1"

from app.api import video as video_api  # noqa: E402
from app.services import deepgram_service, dubbing_service, gemini_service, storage_service  # noqa: E402
from app.services.job_queue import SharedJobQueue, estimate_initial_eta  # noqa: E402


def _dummy_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 2400)
    return buf.getvalue()


def test_deepgram_tts_and_stt_retry_on_remote_protocol_error(monkeypatch):
    valid_wav = _dummy_wav_bytes()
    calls = {"tts": 0, "stt": 0}

    class FakeResp:
        def __init__(self, status_code: int, content: bytes = b"", json_data=None):
            self.status_code = status_code
            self.content = content
            self._json = json_data or {}
            self.text = ""
            self.headers = {"dg-breaks-applied": "0", "dg-char-count": "5", "dg-warnings": ""}

        def json(self):
            return self._json

    class FlakyClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aclose(self):
            pass

        async def post(self, url, **kwargs):
            if "listen" in url:
                calls["stt"] += 1
                if calls["stt"] == 1:
                    raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
                return FakeResp(200, json_data={"results": {"utterances": []}})
            calls["tts"] += 1
            if calls["tts"] == 1:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
            return FakeResp(200, content=valid_wav)

    monkeypatch.setattr(deepgram_service.httpx, "AsyncClient", FlakyClient)
    monkeypatch.setattr(dubbing_service.httpx, "AsyncClient", FlakyClient)

    wav, _, _ = asyncio.run(deepgram_service.synthesize_deepgram_flux_detailed("k", "Hello world"))
    assert wav == valid_wav
    assert calls["tts"] == 2

    stt_res = asyncio.run(dubbing_service._call_deepgram_nova3("k", valid_wav))
    assert "results" in stt_res
    assert calls["stt"] == 2


def test_fifo_queue_ordering_and_cancel_advances_next_job():
    async def _run():
        q = SharedJobQueue()
        started: list[str] = []
        completed: list[str] = []
        gate = asyncio.Event()

        async def job1(entry):
            started.append("job1")
            await gate.wait()
            entry.check_cancelled()
            completed.append("job1")

        async def job2(entry):
            started.append("job2")
            entry.check_cancelled()
            completed.append("job2")

        q.enqueue("p1", "video", estimate_initial_eta("video", 30, "cloud_deepgram"), job1)
        q.enqueue("p2", "pdf", estimate_initial_eta("pdf", 5), job2)

        await asyncio.sleep(0.05)
        st1 = q.get_status("p1")
        st2 = q.get_status("p2")
        assert st1 and st1["status"] == "processing"
        assert st2 and st2["status"] == "pending"
        assert st2["queue_position"] == 2

        q.cancel("p1")
        gate.set()
        await asyncio.sleep(0.1)

        assert q.get_status("p1")["status"] == "cancelled"
        assert q.get_status("p2")["status"] == "completed"
        assert started == ["job1", "job2"]
        assert completed == ["job2"]

    asyncio.run(_run())


def test_cleanup_video_scratch_preserves_editable_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_service.settings, "STORAGE_DIR", str(tmp_path))
    uid, pid = str(uuid.uuid4()), str(uuid.uuid4())
    storage_service.save_source_video(uid, pid, ".mp4", b"src")
    src = storage_service.get_source_video_path(uid, pid)
    final_mp4 = storage_service.get_final_dubbed_video_path(uid, pid, must_exist=False)
    final_mp4.write_bytes(b"final")
    no_voc = storage_service.get_no_vocals_stem_path(uid, pid)
    no_voc.write_bytes(b"bgm")
    src_44k = storage_service.get_source_44k_path(uid, pid)
    src_44k.write_bytes(b"44k")
    voc = storage_service.get_vocals_stem_path(uid, pid)
    voc.write_bytes(b"voc")
    stt = storage_service.get_stt_audio_path(uid, pid)
    stt.write_bytes(b"stt")
    work_dir = storage_service.get_project_work_dir(uid, pid)
    fitted = work_dir / "fitted_0000.wav"
    fitted.write_bytes(b"tmp")

    video_api._cleanup_video_scratch(uid, pid)
    assert src.is_file()
    assert final_mp4.is_file()
    assert no_voc.is_file()
    assert not src_44k.exists()
    assert not voc.exists()
    assert not stt.exists()
    assert not fitted.exists()


def test_pdf_zero_skip_default(monkeypatch):
    async def _fake_call(*args, **kwargs):
        return "SKIP_PAGE", "gemini-3.5-flash-lite", [{"model": "gemini-3.5-flash-lite", "status": "ok"}]

    monkeypatch.setattr(gemini_service, "generate_with_fallback", _fake_call)

    # Default allow_auto_skip=False must NOT skip the page
    script, _, status, _, _ = asyncio.run(
        gemini_service.prepare_page_narration(
            api_key="k",
            raw_text="References: [1] Smith et al. 2024.",
            page_number=14,
            total_pages=14,
            allow_auto_skip=False,
        )
    )
    assert status == "script_ready"
    assert "References" in script

    # Explicit opt-in allow_auto_skip=True allows skipping
    script2, _, status2, _, _ = asyncio.run(
        gemini_service.prepare_page_narration(
            api_key="k",
            raw_text="Copyright 2024",
            page_number=2,
            total_pages=14,
            allow_auto_skip=True,
        )
    )
    assert status2 == "skipped"
    assert script2 == ""


def test_duplicate_email_exact_message_and_case_insensitive_username(tmp_path):
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.core.database import get_db
    from app.main import app
    from app.models import Base

    eng = create_engine(f"sqlite:///{tmp_path / 'auth_dup.db'}", connect_args={"check_same_thread": False})
    SM = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    Base.metadata.create_all(bind=eng)
    app.dependency_overrides[get_db] = lambda: (yield from [SM()])
    try:
        with TestClient(app) as client:
            r1 = client.post("/api/auth/register", json={"username": "AlexOne", "email": "alex@gmail.com", "password": "Password1!"})
            assert r1.status_code == 200

            r_dup_email = client.post("/api/auth/register", json={"username": "OtherUser", "email": "  ALEX@GMAIL.COM ", "password": "Password1!"})
            assert r_dup_email.status_code == 409
            assert r_dup_email.json()["detail"] == "An account with this email already exists. Please sign in."

            r_dup_user = client.post("/api/auth/register", json={"username": "alexone", "email": "alex2@gmail.com", "password": "Password1!"})
            assert r_dup_user.status_code == 409
            assert r_dup_user.json()["detail"] == "Username is already taken."
    finally:
        app.dependency_overrides.clear()
        eng.dispose()


def test_stt_retries_408_and_friendly_error_never_leaks_json(monkeypatch):
    from fastapi import HTTPException
    calls = {"n": 0}

    class FakeResp:
        def __init__(self, code):
            self.status_code = code
            self.text = '{"err_code":"SLOW_UPLOAD","request_id":"abc-123"}'

        def json(self):
            return {"results": {"utterances": []}}

    class Client408:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **kw):
            calls["n"] += 1
            return FakeResp(408 if calls["n"] == 1 else 200)

    monkeypatch.setattr(dubbing_service.httpx, "AsyncClient", Client408)
    res = asyncio.run(dubbing_service._call_deepgram_nova3("k", b"RIFF\x00\x00\x00\x00"))
    assert calls["n"] == 2
    assert "results" in res

    raw_exc = HTTPException(status_code=502, detail='Speech transcription failed (408): {"err_code":"SLOW_UPLOAD","request_id":"xyz"}')
    friendly = video_api._friendly_video_error(raw_exc)
    assert "err_code" not in friendly
    assert "request_id" not in friendly
    assert "{" not in friendly
    assert "timed out" in friendly.lower()


def test_monotonic_queue_progress_and_eta():
    async def _run():
        q = SharedJobQueue()
        gate = asyncio.Event()
        seen_pcts = []

        async def work(entry):
            for p, lbl in ((10, "Separating..."), (36, "Transcribing..."), (60, "Generating voices..."), (89, "Finalizing...")):
                q.update_progress("proj1", p, lbl)
                seen_pcts.append(q.get_status("proj1")["progress_pct"])
            await gate.wait()

        q.enqueue("proj1", "video", estimate_initial_eta("video", 60, "cloud_deepgram"), work)
        await asyncio.sleep(0.05)
        assert seen_pcts == [10, 36, 60, 89]
        assert q.get_status("proj1")["eta_seconds"] >= 1
        gate.set()
        await asyncio.sleep(0.05)
        assert q.get_status("proj1")["progress_pct"] == 100

    asyncio.run(_run())
