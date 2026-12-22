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
os.environ["SKIP_STARTUP_SCHEMA_SYNC"] = "1"
os.environ["JWT_SECRET"] = "test-jwt-secret-phase4"

from app.core.config import settings  # noqa: E402
from app.core.database import get_db  # noqa: E402
from app.main import app

def _verify_otp_from_register(client, reg_res):
    data = reg_res if isinstance(reg_res, dict) else reg_res.json()
    code = data.get("dev_otp")
    assert code, f"Expected dev_otp in register response: {data}"
    vr = client.post("/api/auth/verify-otp", json={"code": code})
    assert vr.status_code == 200, vr.text
    return vr
  # noqa: E402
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
        json={"username": "reader_a", "email": "reader_a@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, r_reg)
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
    _reg_res = client.post(
        "/api/auth/register",
        json={"username": "reader_b", "email": "reader_b@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, _reg_res)
    r_iso = client.get(f"/api/pdf/projects/{project_id}")
    assert r_iso.status_code == 404

    # 9. Log back in as user A & delete project -> removes DB + files
    client.post("/api/auth/login", json={"email": "reader_a@gmail.com", "password": "password123"})
    r_del = client.delete(f"/api/pdf/projects/{project_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert client.get(f"/api/pdf/projects/{project_id}").status_code == 404
    assert not any(storage_dir.rglob("*.pdf"))


def test_narration_modes_image_detection_and_wav_repair(pdf_ctx, monkeypatch):
    client, _, _ = pdf_ctx
    _reg_res = client.post(
        "/api/auth/register",
        json={"username": "modes_user", "email": "modes@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, _reg_res)
    client.put("/api/integrations", json={"gemini_api_key": "AIzaFakeKey1234", "deepgram_api_key": "dg_fake_1234"})

    # PDF with page 1 = image/blank (<25 chars), page 2 = normal text
    doc = pymupdf.open()
    doc.new_page()  # blank/image-based page
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Exact Q&A Report: Question 1. What is the throughput? Answer: 1000 req/s.")
    pdf_bytes = doc.tobytes()

    r_up = client.post(
        "/api/pdf/projects",
        data={"title": "Manga & Reports"},
        files={"file": ("mixed.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_up.status_code == 200
    pid = r_up.json()["id"]

    # Page 1 should report has_text=False, is_image_based=True, and NO fake sentence saved
    r_p1 = client.get(f"/api/pdf/projects/{pid}/pages/1")
    assert r_p1.status_code == 200
    assert r_p1.json()["has_text"] is False
    assert r_p1.json()["is_image_based"] is True
    assert r_p1.json()["raw_text"] == ""
    assert r_p1.json()["narration_script"] is None

    # Mock prepare_page_narration to inspect mode & vision JPEG passing
    seen_calls = []

    async def fake_prepare(
        api_key,
        raw_text,
        mode="auto",
        emotional_cues=True,
        tone_hint=None,
        page_image_bytes=None,
        preferred_text_model="auto",
    ):
        seen_calls.append({"mode": mode, "has_img": page_image_bytes is not None, "raw_len": len(raw_text)})
        if mode == "auto" and page_image_bytes is not None:
            return "", "warm", "no_content", "gemini-3.5-flash-lite", []
        if mode == "manga":
            assert page_image_bytes is not None and page_image_bytes[:2] == b"\xff\xd8"
            return "Panel 1: Hero enters!", "dramatic", "script_ready", "gemini-3.5-flash-lite", []
        return raw_text, "clear", "script_ready", "gemini-3.5-flash-lite", []

    monkeypatch.setattr(gemini_service, "prepare_page_narration", fake_prepare)

    # Auto on blank page -> status=no_content, empty narration_script
    r_auto_blank = client.post(f"/api/pdf/projects/{pid}/pages/1/script", json={"mode": "auto"})
    assert r_auto_blank.status_code == 200
    assert r_auto_blank.json()["status"] == "no_content"
    assert r_auto_blank.json()["narration_script"] == ""

    # Manga mode sends PNG bytes
    r_manga = client.post(f"/api/pdf/projects/{pid}/pages/1/script", json={"mode": "manga"})
    assert r_manga.status_code == 200
    assert r_manga.json()["narration_script"] == "Panel 1: Hero enters!"

    # Exact mode on page 2 keeps text verbatim
    r_exact = client.post(f"/api/pdf/projects/{pid}/pages/2/script", json={"mode": "exact"})
    assert r_exact.status_code == 200
    assert "Exact Q&A Report" in r_exact.json()["narration_script"]

    # Streaming WAV repair check (0x7FFFF000 header -> exact frame count)
    valid_wav = _make_dummy_wav(0.5, 24000)
    corrupted_streaming = bytearray(valid_wav)
    corrupted_streaming[40:44] = (0x7FFFF000).to_bytes(4, "little")
    repaired_wav, dur = gemini_service.ensure_wav_bytes(bytes(corrupted_streaming))
    assert repaired_wav[:4] == b"RIFF"
    assert abs(dur - 0.5) < 0.01

    # Mock Deepgram returning streaming WAV and verify 206 Range request works
    class FakeStreamResp:
        status_code = 200
        content = bytes(corrupted_streaming)
        text = ""

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None, json=None):
            return FakeStreamResp()

    monkeypatch.setattr(deepgram_service.httpx, "AsyncClient", FakeAsyncClient)
    r_nar = client.post(f"/api/pdf/projects/{pid}/pages/2/narrate", json={"provider": "deepgram_flux"})
    assert r_nar.status_code == 200
    assert abs(r_nar.json()["duration_sec"] - 0.5) < 0.01

    r_range = client.get(f"/api/pdf/projects/{pid}/pages/2/audio", headers={"Range": "bytes=0-63"})
    assert r_range.status_code in (200, 206)
    assert r_range.content[:4] == b"RIFF"


def test_fallback_chain_cooldown_auth_and_jpeg_compression(pdf_ctx, monkeypatch, tmp_path):
    client, _, _ = pdf_ctx
    gemini_service.clear_model_cooldowns()

    _reg_res = client.post(
        "/api/auth/register",
        json={"username": "fb_user", "email": "fb@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, _reg_res)
    client.put("/api/integrations", json={"gemini_api_key": "AIzaFallbackKey1234", "deepgram_api_key": "dg_fake_1234"})

    # Large 2000x3000 page -> render_page_jpeg must compress to <= 1280px long side JPEG
    doc = pymupdf.open()
    p1 = doc.new_page(width=2000, height=3000)
    p1.insert_text((100, 100), "Oversized cover page")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Second page with sufficient selectable text for narration testing.")
    big_pdf_path = tmp_path / "oversized.pdf"
    doc.save(str(big_pdf_path))
    jpeg_bytes = gemini_service.types and __import__("app.services.pdf_service", fromlist=["render_page_jpeg"]).render_page_jpeg(big_pdf_path, 1)
    assert jpeg_bytes[:2] == b"\xff\xd8"
    pix_check = pymupdf.Pixmap(jpeg_bytes)
    assert max(pix_check.width, pix_check.height) <= 1280

    pdf_bytes = big_pdf_path.read_bytes()
    r_up = client.post(
        "/api/pdf/projects",
        data={"title": "Fallback Test"},
        files={"file": ("fb.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_up.status_code == 200
    pid = r_up.json()["id"]

    # 1. Primary gemini-3.5-flash-lite succeeds -> returns model_used
    called_models = []

    async def mock_primary(client_arg, model_name, contents, thinking_level):
        called_models.append(model_name)
        return "Primary script"

    monkeypatch.setattr(gemini_service, "_call_genai_async", mock_primary)
    r_p1 = client.post(f"/api/pdf/projects/{pid}/pages/2/script", json={"mode": "clean"})
    assert r_p1.status_code == 200
    assert r_p1.json()["model_used"] == "gemini-3.5-flash-lite"
    assert called_models == ["gemini-3.5-flash-lite"]

    # 2. 429 on 3.5-flash-lite + 503 on 3.1-flash-lite -> falls back to gemma-4-26b-a4b-it
    called_models.clear()

    async def mock_fallback(client_arg, model_name, contents, thinking_level):
        called_models.append(model_name)
        if model_name == "gemini-3.5-flash-lite":
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        if model_name == "gemini-3.1-flash-lite":
            raise RuntimeError("503 UNAVAILABLE")
        if model_name == "gemma-4-26b-a4b-it":
            return "Gemma fallback script"
        raise AssertionError(f"Unexpected model {model_name}")

    monkeypatch.setattr(gemini_service, "_call_genai_async", mock_fallback)
    r_fb = client.post(f"/api/pdf/projects/{pid}/pages/2/script", json={"mode": "clean"})
    assert r_fb.status_code == 200
    assert r_fb.json()["model_used"] == "gemma-4-26b-a4b-it"
    assert called_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-26b-a4b-it"]

    # 3. Cooldown skips recently 429'd 3.5-flash-lite & 503'd 3.1-flash-lite on next call
    called_models.clear()
    r_cd = client.post(f"/api/pdf/projects/{pid}/pages/2/script", json={"mode": "clean"})
    assert r_cd.status_code == 200
    assert r_cd.json()["model_used"] == "gemma-4-26b-a4b-it"
    assert called_models == ["gemma-4-26b-a4b-it"]

    # 4. 401/403 auth error does NOT trigger fallback -> returns 401 immediately
    gemini_service.clear_model_cooldowns()
    called_models.clear()

    async def mock_auth_err(client_arg, model_name, contents, thinking_level):
        called_models.append(model_name)
        raise RuntimeError("401 API_KEY_INVALID")

    monkeypatch.setattr(gemini_service, "_call_genai_async", mock_auth_err)
    r_auth = client.post(f"/api/pdf/projects/{pid}/pages/2/script", json={"mode": "clean"})
    assert r_auth.status_code == 401
    assert called_models == ["gemini-3.5-flash-lite"]


def test_timeout_logging_deepgram_chunking_and_video_pipeline(pdf_ctx, monkeypatch, tmp_path):
    import asyncio
    import time
    from app.services import pdf_service, video_service

    client, _, _ = pdf_ctx
    gemini_service.clear_model_cooldowns()

    _reg_res = client.post(
        "/api/auth/register",
        json={"username": "vid_user", "email": "vid@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, _reg_res)
    client.put("/api/integrations", json={"gemini_api_key": "AIzaVidKey1234", "deepgram_api_key": "dg_vid_1234"})

    # 1. TimeoutError produces non-empty error reason & falls back to gemma-4-26b-a4b-it
    async def mock_timeout_then_gemma(client_arg, model_name, contents, thinking_level):
        if model_name == "gemini-3.5-flash-lite":
            raise asyncio.TimeoutError()
        if model_name == "gemini-3.1-flash-lite":
            raise RuntimeError("503 UNAVAILABLE")
        return "Recovered after timeout."

    monkeypatch.setattr(gemini_service, "_call_genai_async", mock_timeout_then_gemma)
    doc = pymupdf.open()
    p1 = doc.new_page(width=600, height=900)
    p1.insert_text((72, 72), "Vertical cover page with enough text for extraction testing.")
    p2 = doc.new_page(width=1200, height=600)
    p2.insert_text((72, 72), "Wide landscape spread page with enough text for narration.")
    pdf_bytes = doc.tobytes()

    r_up = client.post(
        "/api/pdf/projects",
        data={"title": "Mixed Video Test"},
        files={"file": ("vid.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_up.status_code == 200
    pid = r_up.json()["id"]

    r_to = client.post(f"/api/pdf/projects/{pid}/pages/1/script", json={"mode": "clean"})
    assert r_to.status_code == 200
    attempts = r_to.json()["fallback_attempts"]
    assert any("TimeoutError" in a.get("reason", "") for a in attempts)
    assert r_to.json()["model_used"] == "gemma-4-26b-a4b-it"

    # 2. Deepgram >2,000-char chunking + 0x7FFFF000 WAV repair + stitching
    long_script = ("This is a long sentence for chunking verification. " * 50).strip()
    assert len(long_script) > 2000
    chunk_requests = []
    valid_wav = _make_dummy_wav(0.25, 24000)
    streaming_wav = bytearray(valid_wav)
    streaming_wav[40:44] = (0x7FFFF000).to_bytes(4, "little")

    class FakeChunkResp:
        status_code = 200
        content = bytes(streaming_wav)
        text = ""

    class FakeChunkAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None, json=None):
            chunk_requests.append(json["text"])
            assert len(json["text"]) <= 1900
            return FakeChunkResp()

    monkeypatch.setattr(deepgram_service.httpx, "AsyncClient", FakeChunkAsyncClient)
    stitched_wav, stitched_dur = asyncio.run(
        deepgram_service.synthesize_deepgram_flux("dg_vid_1234", long_script)
    )
    assert len(chunk_requests) >= 2
    assert stitched_wav[:4] == b"RIFF"
    assert abs(stitched_dur - 0.25 * len(chunk_requests)) < 0.05

    # 3. Direct video_service build_page_clip + concat_page_clips -> valid MP4 (ftyp)
    if video_service.is_ffmpeg_available():
        test_pdf = tmp_path / "test_vid.pdf"
        test_pdf.write_bytes(pdf_bytes)
        j1 = pdf_service.render_page_jpeg(test_pdf, 1)
        j2 = pdf_service.render_page_jpeg(test_pdf, 2)
        wav_file = tmp_path / "p1.wav"
        wav_file.write_bytes(valid_wav)
        c1 = tmp_path / "c1.mp4"
        c2 = tmp_path / "c2.mp4"
        asyncio.run(video_service.build_page_clip(j1, wav_file, c1, tmp_path / "w"))
        asyncio.run(video_service.build_page_clip(j2, None, c2, tmp_path / "w"))
        final_mp4 = tmp_path / "final.mp4"
        asyncio.run(video_service.concat_page_clips([c1, c2], final_mp4, tmp_path / "w"))
        mp4_bytes = final_mp4.read_bytes()
        assert b"ftyp" in mp4_bytes[:32]

    # 4. Full background job: POST /generate (202) -> GET /status (completed) -> GET /video (200 & 206)
    gemini_service.clear_model_cooldowns()

    async def mock_short_narration(*a, **kw):
        return "Short page narration."

    monkeypatch.setattr(gemini_service, "_call_genai_async", mock_short_narration)

    r_gen = client.post(
        f"/api/pdf/projects/{pid}/generate",
        json={"start_page": 1, "end_page": 2, "voice_id": "flux-haley-en", "force_regenerate": True},
    )
    assert r_gen.status_code == 202

    st_data = None
    for _ in range(60):
        r_st = client.get(f"/api/pdf/projects/{pid}/status")
        assert r_st.status_code == 200
        st_data = r_st.json()
        if st_data["state"] in ("completed", "failed"):
            break
        time.sleep(0.25)

    assert st_data is not None and st_data["state"] == "completed", f"Job did not complete: {st_data}"
    assert st_data["video_ready"] is True
    assert st_data["video_stale"] is False

    r_vid = client.get(f"/api/pdf/projects/{pid}/video")
    assert r_vid.status_code == 200
    assert r_vid.headers["content-type"].startswith("video/mp4")
    assert b"ftyp" in r_vid.content[:32]

    r_vid_rng = client.get(f"/api/pdf/projects/{pid}/video", headers={"Range": "bytes=0-127"})
    assert r_vid_rng.status_code == 206
    assert len(r_vid_rng.content) == 128

    # 5. POST /pages/1/regenerate sets video_stale=True, POST /video/rebuild clears it
    r_regen = client.post(
        f"/api/pdf/projects/{pid}/pages/1/regenerate",
        json={"instruction": "Summarize in an excited tone"},
    )
    assert r_regen.status_code == 200
    assert r_regen.json()["last_prompt"] == "Summarize in an excited tone"

    r_st_stale = client.get(f"/api/pdf/projects/{pid}/status")
    assert r_st_stale.json()["video_stale"] is True

    r_reb = client.post(f"/api/pdf/projects/{pid}/video/rebuild")
    assert r_reb.status_code == 202
    for _ in range(40):
        r_st2 = client.get(f"/api/pdf/projects/{pid}/status")
        if r_st2.json()["state"] == "completed":
            assert r_st2.json()["video_stale"] is False
            break
        time.sleep(0.2)


def test_three_stage_parallel_order_partial_failure_and_sdk_config(pdf_ctx, monkeypatch):
    import asyncio
    import time
    from app.services import video_service

    # 1. SDK config & fallback list assertions
    assert "gemini-2.5-flash-lite" not in gemini_service.TEXT_MODEL_FALLBACKS
    c = gemini_service.build_async_genai_client("dummy-key")
    opts = c._api_client._http_options
    assert opts.timeout == gemini_service.HTTP_TIMEOUT_MS
    assert opts.retry_options is not None and opts.retry_options.attempts == 1

    client, _, _ = pdf_ctx
    gemini_service.clear_model_cooldowns()
    _reg_res = client.post(
        "/api/auth/register",
        json={"username": "stage_user", "email": "stage@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, _reg_res)
    client.put("/api/integrations", json={"gemini_api_key": "AIzaStageKey1234", "deepgram_api_key": "dg_stage_1234"})

    # 3-page PDF: page 1 & 3 have text, page 2 is blank/image (<25 chars) and will fail all readers
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one has plenty of text for stage ordering verification.")
    doc.new_page()  # Page 2 (<25 chars)
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Page three also has plenty of text for stage ordering verification.")
    r_up = client.post(
        "/api/pdf/projects",
        data={"title": "3-Stage Order Test"},
        files={"file": ("3stage.pdf", doc.tobytes(), "application/pdf")},
    )
    assert r_up.status_code == 200
    pid = r_up.json()["id"]

    events = []
    valid_wav = _make_dummy_wav(0.25, 24000)

    async def fake_prepare(api_key, raw_text, page_number=0, **kwargs):
        events.append(("s1_start", page_number))
        await asyncio.sleep(0.05)
        if page_number == 2:
            events.append(("s1_fail", page_number))
            raise gemini_service.HTTPException(status_code=502, detail="Reader exhausted")
        events.append(("s1_end", page_number))
        return f"Script for page {page_number}", "clear", "script_ready", "gemini-3.5-flash-lite", []

    async def fake_tts_detailed(api_key, script, page_number=0, **kwargs):
        events.append(("s2_start", page_number))
        await asyncio.sleep(0.05)
        events.append(("s2_end", page_number))
        return valid_wav, 0.25, {"dg-breaks-applied": "0"}

    orig_build = video_service.build_page_clip

    async def wrapped_build(page_jpeg, wav_path, clip_out_path, work_dir, silent_seconds=2.0):
        pno = int(clip_out_path.stem.split("_")[1])
        events.append(("s3_start", pno))
        res = await orig_build(page_jpeg, wav_path, clip_out_path, work_dir, silent_seconds=silent_seconds)
        events.append(("s3_end", pno))
        return res

    monkeypatch.setattr(gemini_service, "prepare_page_narration", fake_prepare)
    monkeypatch.setattr(deepgram_service, "synthesize_deepgram_flux_detailed", fake_tts_detailed)
    monkeypatch.setattr(video_service, "build_page_clip", wrapped_build)

    r_gen = client.post(
        f"/api/pdf/projects/{pid}/generate",
        json={"start_page": 1, "end_page": 3, "doc_type": "manga_comic", "force_regenerate": True},
    )
    assert r_gen.status_code == 202

    st_data = None
    for _ in range(80):
        st_data = client.get(f"/api/pdf/projects/{pid}/status").json()
        if st_data["state"] in ("completed", "failed"):
            break
        time.sleep(0.2)

    assert st_data is not None and st_data["state"] == "completed"
    assert st_data["video_ready"] is True

    # Verify strict stage barriers: max(s1_end/fail) < min(s2_start) and max(s2_end) < min(s3_start)
    s1_indices = [i for i, (ev, _) in enumerate(events) if ev.startswith("s1_")]
    s2_indices = [i for i, (ev, _) in enumerate(events) if ev.startswith("s2_")]
    s3_indices = [i for i, (ev, _) in enumerate(events) if ev.startswith("s3_")]
    assert max(s1_indices) < min(s2_indices)
    assert max(s2_indices) < min(s3_indices)

    # Verify concurrency within Stage 1 & Stage 2 (at least two starts before first end)
    s1_first_end = next(i for i, (ev, _) in enumerate(events) if ev in ("s1_end", "s1_fail"))
    assert sum(1 for i in range(s1_first_end) if events[i][0] == "s1_start") >= 2
    s2_first_end = next(i for i, (ev, _) in enumerate(events) if ev == "s2_end")
    assert sum(1 for i in range(s2_first_end) if events[i][0] == "s2_start") >= 2

    # Verify page 2 was marked skipped_reader_failed while pages 1 & 3 succeeded
    by_page = {p["page_number"]: p for p in st_data["pages"]}
    assert by_page[2]["status"] == "skipped_reader_failed"
    assert by_page[1]["has_audio"] is True and by_page[3]["has_audio"] is True

    r_vid = client.get(f"/api/pdf/projects/{pid}/video")
    assert r_vid.status_code == 200 and b"ftyp" in r_vid.content[:32]


def test_deepgram_pause_validator_and_true_skip_concat(pdf_ctx, monkeypatch):
    import asyncio
    import time
    from app.services import video_service

    # 1. Deepgram pause validator checks
    raw = (
        "Hello. {pause:{duration_ms:700}} World! {pause:{duration_ms:750}} Next. "
        "\\{pause:1.0s\\} {pause:{duration_ms:600}} End <short pause>."
    )
    norm = deepgram_service.normalize_flux_pauses(raw)
    assert "{pause:{duration_ms:700}}" in norm
    assert "{pause:{duration_ms:800}}" in norm
    # Adjacent 1000ms + 600ms collapsed into a single 1000ms pause
    assert "{pause:{duration_ms:1000}}" in norm
    assert "{pause:{duration_ms:600}}" not in norm
    assert "<short pause>" not in norm

    # >8 pauses capped to 8
    many_pauses = " ".join(f"Word{i} {{pause:{{duration_ms:500}}}}" for i in range(12)) + " final."
    chunks = deepgram_service.split_text_chunks(deepgram_service.normalize_flux_pauses(many_pauses))
    assert len(chunks) == 1
    assert len(deepgram_service._CANONICAL_PAUSE_RE.findall(chunks[0])) <= 8

    # speed=1.3 clamped to 1.15 when pauses present + no pronunciation param
    captured_params = []
    valid_wav = _make_dummy_wav(0.25, 24000)

    class FakePauseResp:
        status_code = 200
        content = valid_wav
        text = ""
        headers = {"dg-breaks-applied": "1", "dg-char-count": "20", "dg-warnings": ""}

    class FakePauseClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None, json=None):
            captured_params.append(params)
            return FakePauseResp()

    monkeypatch.setattr(deepgram_service.httpx, "AsyncClient", FakePauseClient)
    asyncio.run(
        deepgram_service.synthesize_deepgram_flux_detailed(
            "dg_test",
            "Wait! {pause:{duration_ms:700}} What?!",
            speed=1.3,
            expressivity=2,
            page_number=1,
        )
    )
    assert captured_params[0]["speed"] == 1.15
    assert "pronunciation" not in captured_params[0]
    assert captured_params[0]["normalize_volume"] == "true"

    # 2. SKIP_PAGE exclusion from final.mp4 concat + page_number=3 passed on /regenerate
    client, _, _ = pdf_ctx
    gemini_service.clear_model_cooldowns()
    _reg_res = client.post(
        "/api/auth/register",
        json={"username": "skip_user", "email": "skip@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, _reg_res)
    client.put("/api/integrations", json={"gemini_api_key": "AIzaSkipKey1234", "deepgram_api_key": "dg_skip_1234"})

    doc = pymupdf.open()
    for i in range(1, 6):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i} has plenty of content for testing skip and concat behavior.")
    r_up = client.post(
        "/api/pdf/projects",
        data={"title": "Skip Test 5p"},
        files={"file": ("skip5.pdf", doc.tobytes(), "application/pdf")},
    )
    pid = r_up.json()["id"]

    seen_page_nums = []

    async def fake_prepare_skip(api_key, raw_text, page_number=1, **kwargs):
        seen_page_nums.append(page_number)
        if page_number == 3 and not kwargs.get("user_instruction"):
            return "", "clear", "skipped", "gemini-3.5-flash-lite", []
        return f"Narration for page {page_number} {{pause:{{duration_ms:700}}}} right here.", "clear", "script_ready", "gemini-3.5-flash-lite", []

    concat_clip_counts = []
    orig_concat = video_service.concat_page_clips

    async def wrapped_concat(clip_paths, final_mp4_path, work_dir):
        concat_clip_counts.append(len(clip_paths))
        return await orig_concat(clip_paths, final_mp4_path, work_dir)

    monkeypatch.setattr(gemini_service, "prepare_page_narration", fake_prepare_skip)
    monkeypatch.setattr(video_service, "concat_page_clips", wrapped_concat)

    r_gen = client.post(
        f"/api/pdf/projects/{pid}/generate",
        json={"start_page": 1, "end_page": 5, "doc_type": "manga_comic", "force_regenerate": True},
    )
    assert r_gen.status_code == 202

    st = None
    for _ in range(80):
        st = client.get(f"/api/pdf/projects/{pid}/status").json()
        if st["state"] in ("completed", "failed"):
            break
        time.sleep(0.2)

    assert st is not None and st["state"] == "completed"
    # 5 pages with page 3 skipped -> only 4 clips stitched
    assert concat_clip_counts[-1] == 4
    by_pg = {p["page_number"]: p for p in st["pages"]}
    assert by_pg[3]["skipped"] is True

    # Regenerate page 3 with prompt -> passes page_number=3 (never 0) and returns prev_duration_sec + duration_sec
    seen_page_nums.clear()
    r_reg3 = client.post(
        f"/api/pdf/projects/{pid}/pages/3/regenerate",
        json={"instruction": "Give a playful 1-sentence bridge skipping credits"},
    )
    assert r_reg3.status_code == 200
    assert seen_page_nums == [3]
    body3 = r_reg3.json()
    assert body3["skipped"] is False
    assert body3["duration_sec"] > 0
    assert "Regenerated:" in (body3["message"] or "")


def test_stage0_doc_profiler_universal_prompts_and_guards(pdf_ctx, monkeypatch):
    import asyncio
    import time
    from app.services import storage_service

    # 1. Plain key/value parser check
    parsed = gemini_service.parse_doc_profile_response(
        "DOC_TYPE: manga_comic\n"
        "TONE: dramatic_cinematic\n"
        "READING_ORDER: rtl\n"
        "SUGGESTED_EXPRESSIVITY: 2\n"
        "LANGUAGE_HINT: ja\n"
        "KNOWN_NAMES: Tanjiro, Nezuko\n"
        "DOCUMENT_SUMMARY: Action manga in snowy mountains.\n"
        "NARRATION_RULES: Read RTL with vivid action and emotion.",
        sample_pages=[1, 2],
        doc_title="Demon Slayer",
    )
    assert parsed["doc_type"] == "manga_comic"
    assert parsed["reading_order"] == "rtl"
    assert parsed["suggested_expressivity"] == 2
    assert parsed["language_hint"] == "ja"
    assert "Tanjiro" in parsed["known_names"]

    # 2. Distinct prompt checks across all document types + non-English rule
    captured_prompts = []

    async def capture_prompt_genai(client_arg, model_name, contents, thinking_level):
        txt = contents[0] if isinstance(contents, list) else contents
        captured_prompts.append(txt)
        return "Sample narration output."

    monkeypatch.setattr(gemini_service, "_call_genai_async", capture_prompt_genai)

    async def run_prompt_checks():
        for dtype, expected_phrase in [
            ("manga_comic", "CINEMATIC MANGA / COMIC STORYTELLER"),
            ("research_report", "ANALYTICAL RESEARCH NARRATOR"),
            ("educational_textbook", "CLEAR EDUCATIONAL TEACHER"),
            ("qa_worksheet", "{pause:{duration_ms:1000}}"),
            ("exact_verbatim", "EXACT VERBATIM"),
            ("other_custom", "Podcast teaser for students"),
        ]:
            captured_prompts.clear()
            prof = {
                "doc_type": dtype,
                "tone": "test_tone",
                "reading_order": "rtl" if dtype == "manga_comic" else "ltr",
                "suggested_expressivity": 1,
                "language_hint": "ja" if dtype == "manga_comic" else "en",
                "known_names": "Tanjiro",
                "document_summary": "Summary.",
                "narration_rules": "Podcast teaser for students" if dtype == "other_custom" else "Rules.",
            }
            await gemini_service.prepare_page_narration(
                api_key="AIzaTest",
                raw_text="Some page text content over twenty five chars.",
                page_image_bytes=b"\xff\xd8\xff\xd9",
                doc_profile=prof,
                custom_brief="Podcast teaser for students" if dtype == "other_custom" else None,
                page_number=2,
                total_pages=5,
            )
            assert expected_phrase in captured_prompts[0]
            if dtype == "manga_comic":
                assert "right-to-left" in captured_prompts[0]
                assert "SKIP_PAGE" in captured_prompts[0]
                assert "ENGLISH" in captured_prompts[0]

    asyncio.run(run_prompt_checks())

    # 3. API checks: other_custom blank brief -> 400; Stage 0 failure -> heuristic_fallback;
    #    all-pages-skipped guard -> valid final.mp4; expressivity=None uses profile, explicit overrides.
    client, _, _ = pdf_ctx
    gemini_service.clear_model_cooldowns()
    r_reg = client.post(
        "/api/auth/register",
        json={"username": "prof_user", "email": "prof@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, r_reg)
    uid = r_reg.json()["id"]
    client.put("/api/integrations", json={"gemini_api_key": "AIzaProfKey1234", "deepgram_api_key": "dg_prof_1234"})

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Copyright 2025 Test Publisher. All rights reserved. ISBN 123-456.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Chapter 1: Abstract and Methodology of Neural Audio.")
    r_up = client.post(
        "/api/pdf/projects",
        data={"title": "Profiler Test"},
        files={"file": ("prof.pdf", doc.tobytes(), "application/pdf")},
    )
    pid = r_up.json()["id"]

    # Blank custom_brief with other_custom -> 400
    r_bad_custom = client.post(
        f"/api/pdf/projects/{pid}/generate",
        json={"doc_type": "other_custom", "custom_brief": "   "},
    )
    assert r_bad_custom.status_code == 400

    # Stage 0 fails -> heuristic_fallback + all-pages-skipped guard + expressivity=None
    async def fail_profile_only(client_arg, model_name, contents, thinking_level):
        txt = contents[0] if isinstance(contents, list) else contents
        if "Allowed DOC_TYPE values" in txt:
            raise RuntimeError("503 UNAVAILABLE")
        return "SKIP_PAGE"

    monkeypatch.setattr(gemini_service, "_call_genai_async", fail_profile_only)
    seen_expr = []
    valid_wav = _make_dummy_wav(0.25, 24000)

    async def fake_dg(api_key, script, voice_id="flux-haley-en", speed=1.0, expressivity=None, page_number=1):
        seen_expr.append(expressivity)
        return valid_wav, 0.25, {"dg-breaks-applied": "0"}

    monkeypatch.setattr(deepgram_service, "synthesize_deepgram_flux_detailed", fake_dg)

    r_gen = client.post(
        f"/api/pdf/projects/{pid}/generate",
        json={"start_page": 1, "end_page": 2, "doc_type": "auto", "expressivity": None, "force_regenerate": True},
    )
    assert r_gen.status_code == 202

    st = None
    for _ in range(80):
        st = client.get(f"/api/pdf/projects/{pid}/status").json()
        if st["state"] in ("completed", "failed"):
            break
        time.sleep(0.2)

    assert st is not None and st["state"] == "completed"
    assert st["video_ready"] is True
    assert st["doc_profile"] is not None
    assert st["doc_profile"]["source"] == "heuristic_fallback"
    assert storage_service.get_doc_profile_path(uid, pid).is_file()
    # All-pages-skipped guard unskipped page 1 with bridge text and used suggested_expressivity
    assert seen_expr[0] == st["doc_profile"]["suggested_expressivity"]

    # Explicit expressivity=-2 overrides suggested_expressivity
    seen_expr.clear()
    r_gen2 = client.post(
        f"/api/pdf/projects/{pid}/generate",
        json={"start_page": 1, "end_page": 2, "doc_type": "auto", "expressivity": -2, "force_regenerate": True},
    )
    assert r_gen2.status_code == 202
    for _ in range(80):
        st2 = client.get(f"/api/pdf/projects/{pid}/status").json()
        if st2["state"] in ("completed", "failed"):
            break
        time.sleep(0.2)
    assert -2 in seen_expr


def test_calm_defaults_skip_pages_detail_level_and_grounding(monkeypatch):
    import asyncio
    from fastapi import HTTPException
    from app.api.pdf import parse_skip_pages
    from app.schemas.pdf import GenerateVideoRequest

    # 1. Calm voice & speed defaults; flux-haley-en removed from curated list
    voice_ids = [v["id"] for v in deepgram_service.DEEPGRAM_FLUX_VOICES]
    assert voice_ids[0] == "flux-cliff-en"
    assert "flux-sean-en" in voice_ids
    assert "flux-haley-en" not in voice_ids

    req_default = GenerateVideoRequest()
    assert req_default.voice_id == "flux-cliff-en"
    assert req_default.speed == 1.0
    assert req_default.expressivity == 0
    assert req_default.detail_level == "moderate"

    # Pause sanitizer: drops comma/mid-clause pauses and caps at 4 per page
    raw_pauses = (
        "Now, {pause:{duration_ms:700}} Tanjiro walks out. {pause:{duration_ms:800}} "
        "It is cold {pause:{duration_ms:600}} here. {pause:{duration_ms:700}} "
        "Two. {pause:{duration_ms:700}} Three. {pause:{duration_ms:700}} "
        "Four. {pause:{duration_ms:700}} Five. {pause:{duration_ms:700}} Six."
    )
    sanitized = deepgram_service.normalize_flux_pauses(raw_pauses)
    assert "Now, Tanjiro" in sanitized
    assert "cold here." in sanitized
    assert sanitized.count("{pause:{duration_ms:") == 4

    # 2. skip_pages parsing & validation
    assert parse_skip_pages("3, 5-6, 99", 1, 10) == {3, 5, 6}
    assert parse_skip_pages(None, 1, 5) == set()
    try:
        parse_skip_pages("1-3", 1, 3)
        assert False, "Expected HTTPException when all pages skipped"
    except HTTPException as exc:
        assert exc.status_code == 400

    try:
        parse_skip_pages("abc", 1, 5)
        assert False, "Expected HTTPException on malformed skip_pages"
    except HTTPException as exc:
        assert exc.status_code == 400

    # 3. detail_level & strict visual grounding rule in prepare_page_narration
    captured_prompts: list[str] = []

    async def fake_fallback(api_key, contents, **kwargs):
        prompt_str = contents[0] if isinstance(contents, list) else contents
        captured_prompts.append(prompt_str)
        return "Two figures appear near the house.", "gemini-3.5-flash-lite", []

    monkeypatch.setattr(gemini_service, "generate_with_fallback", fake_fallback)

    for lvl, expected_marker in [
        ("concise", "DETAIL LEVEL — CONCISE"),
        ("moderate", "DETAIL LEVEL — MODERATE"),
        ("descriptive", "DETAIL LEVEL — DESCRIPTIVE"),
    ]:
        asyncio.run(
            gemini_service.prepare_page_narration(
                api_key="fake",
                raw_text="",
                mode="manga",
                page_image_bytes=b"\xff\xd8\xff\xe0dummy",
                detail_level=lvl,  # type: ignore[arg-type]
            )
        )
        assert expected_marker in captured_prompts[-1]
        assert "STRICT VISUAL GROUNDING" in captured_prompts[-1]
        assert "NEVER assume or invent character names OR relationships" in captured_prompts[-1]
