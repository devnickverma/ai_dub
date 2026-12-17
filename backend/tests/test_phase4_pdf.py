"""Phase 4 smoke tests: PDF upload, lazy PyMuPDF extraction, Gemini TTS & Deepgram Flux mocking, caching, isolation."""

import base64
import io
import os
import sys
import wave
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ["MASTER_ENCRYPTION_KEY"] = base64.b64encode(os.urandom(32)).decode("ascii")
os.environ["JWT_SECRET"] = "test-jwt-secret-phase4"

from app.core.config import settings  # noqa: E402
from app.core.database import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Base, UsageLog  # noqa: E402
from app.services import deepgram_service, gemini_service  # noqa: E402


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Chapter One: The Dawn of Expressive Audio.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Chapter Two: Prefetching makes reading seamless.")
    return doc.tobytes()


def _make_dummy_wav(seconds: float = 0.25, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


@pytest.fixture()
def pdf_ctx(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_phase4.db"
    storage_dir = tmp_path / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", str(storage_dir))

    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client, TestingSessionLocal, storage_dir
    app.dependency_overrides.clear()
    engine.dispose()


def test_pdf_lifecycle_caching_and_isolation(pdf_ctx, monkeypatch):
    client, SessionMaker, storage_dir = pdf_ctx
    pdf_bytes = _make_sample_pdf_bytes()

    # 1. Unauthenticated upload -> 401
    r_unauth = client.post(
        "/api/pdf/projects",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_unauth.status_code == 401

    # Register user A
    r_reg = client.post(
        "/api/auth/register",
        json={"username": "reader_a", "email": "reader_a@example.com", "password": "password123"},
    )
    assert r_reg.status_code == 200

    # 2. Reject non-PDF upload
    r_bad = client.post(
        "/api/pdf/projects",
        files={"file": ("fake.pdf", b"not a pdf file", "application/pdf")},
    )
    assert r_bad.status_code == 400

    # 3. Upload valid 2-page PDF
    r_up = client.post(
        "/api/pdf/projects",
        data={"title": "Test Audiobook"},
        files={"file": ("book.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_up.status_code == 200
    proj = r_up.json()
    project_id = proj["id"]
    assert proj["title"] == "Test Audiobook"
    assert proj["page_count"] == 2
    assert proj["generated_pages_count"] == 0

    # List & Get project
    r_list = client.get("/api/pdf/projects")
    assert r_list.status_code == 200
    assert len(r_list.json()) == 1

    r_get = client.get(f"/api/pdf/projects/{project_id}")
    assert r_get.status_code == 200
    assert r_get.json()["page_count"] == 2

    # Stream PDF file
    r_file = client.get(f"/api/pdf/projects/{project_id}/file")
    assert r_file.status_code == 200
    assert r_file.headers["content-type"].startswith("application/pdf")
    assert r_file.content.startswith(b"%PDF-")

    # 4. Lazy page 1 extraction
    r_p1 = client.get(f"/api/pdf/projects/{project_id}/pages/1")
    assert r_p1.status_code == 200
    assert "Chapter One" in r_p1.json()["raw_text"]

    # 5. Missing API key -> 400
    r_nokey = client.post(f"/api/pdf/projects/{project_id}/pages/1/narrate", json={"provider": "gemini_tts"})
    assert r_nokey.status_code == 400

    # Save BYOK keys for user A
    r_keys = client.put(
        "/api/integrations",
        json={"gemini_api_key": "AIzaFakeGeminiKey1234", "deepgram_api_key": "dg_fake_key_5678"},
    )
    assert r_keys.status_code == 200

    # Manual script edit
    r_edit = client.put(
        f"/api/pdf/projects/{project_id}/pages/1/script",
        json={"narration_script": "Chapter One. <short pause> The Dawn of Expressive Audio."},
    )
    assert r_edit.status_code == 200
    assert r_edit.json()["status"] == "script_ready"

    # 6. Mocked Gemini TTS narration + caching
    gemini_calls = 0

    def fake_gemini_tts(**kwargs):
        nonlocal gemini_calls
        gemini_calls += 1
        return _make_dummy_wav(0.5), 0.5

    monkeypatch.setattr(gemini_service, "synthesize_gemini_tts", fake_gemini_tts)

    r_nar1 = client.post(
        f"/api/pdf/projects/{project_id}/pages/1/narrate",
        json={"provider": "gemini_tts", "voice_id": "Kore", "emotion_style": "warm narrator"},
    )
    assert r_nar1.status_code == 200
    assert r_nar1.json()["status"] == "audio_ready"
    assert r_nar1.json()["cached"] is False
    assert gemini_calls == 1

    # Repeat call without force_regenerate should return cached audio without calling Gemini again
    r_nar_cached = client.post(
        f"/api/pdf/projects/{project_id}/pages/1/narrate",
        json={"provider": "gemini_tts"},
    )
    assert r_nar_cached.status_code == 200
    assert r_nar_cached.json()["cached"] is True
    assert gemini_calls == 1

    # Stream WAV audio
    r_wav = client.get(f"/api/pdf/projects/{project_id}/pages/1/audio")
    assert r_wav.status_code == 200
    assert r_wav.headers["content-type"] == "audio/wav"
    assert r_wav.content[:4] == b"RIFF"

    # 7. Mocked Deepgram Flux on page 2 strips <short pause> tags
    captured_dg_text = {}

    class FakeResp:
        status_code = 200
        content = _make_dummy_wav(0.4)
        text = ""

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None, json=None):
            captured_dg_text["text"] = json["text"]
            captured_dg_text["params"] = params
            return FakeResp()

    monkeypatch.setattr(deepgram_service.httpx, "AsyncClient", FakeAsyncClient)

    client.put(
        f"/api/pdf/projects/{project_id}/pages/2/script",
        json={"narration_script": "Chapter Two. <short pause> Prefetching works!"},
    )
    r_dg = client.post(
        f"/api/pdf/projects/{project_id}/pages/2/narrate",
        json={"provider": "deepgram_flux", "voice_id": "flux-haley-en", "speed": 1.1, "expressivity": 1},
    )
    assert r_dg.status_code == 200
    assert "<short pause>" not in captured_dg_text["text"]
    assert captured_dg_text["text"] == "Chapter Two. Prefetching works!"

    # Verify usage logs recorded
    with SessionMaker() as db:
        logs = db.query(UsageLog).all()
        assert len(logs) == 2

    # 8. User B isolation -> 404
    client.post("/api/auth/logout")
    client.post(
        "/api/auth/register",
        json={"username": "reader_b", "email": "reader_b@example.com", "password": "password123"},
    )
    r_iso = client.get(f"/api/pdf/projects/{project_id}")
    assert r_iso.status_code == 404

    # 9. Log back in as user A & delete project -> removes DB + files
    client.post("/api/auth/login", json={"email": "reader_a@example.com", "password": "password123"})
    r_del = client.delete(f"/api/pdf/projects/{project_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert client.get(f"/api/pdf/projects/{project_id}").status_code == 404
    assert not any(storage_dir.rglob("*.pdf"))
