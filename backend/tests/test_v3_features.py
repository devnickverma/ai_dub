"""Tests for v3 features: Deepgram BREAK_SYNTAX_INVALID guard, pipelined PDF, 2-line subtitles,
Video custom time-frame validation, and Pocket TTS 1-to-1 distinct voice-bank mapping."""

import base64
import io
import os
import sys
import time
import wave
from pathlib import Path

import httpx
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
os.environ["JWT_SECRET"] = "test-jwt-secret-v3"

from app.core.config import settings  # noqa: E402
from app.core.database import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Base  # noqa: E402
from app.services import deepgram_service, subtitle_service  # noqa: E402


def _make_dummy_wav(seconds: float = 0.25, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def _make_sample_pdf_bytes(num_pages: int = 3) -> bytes:
    doc = pymupdf.open()
    for i in range(1, num_pages + 1):
        p = doc.new_page()
        p.insert_text((72, 72), f"Page {i}: Narration test content for chapter {i}.")
    return doc.tobytes()


@pytest.fixture()
def v3_ctx(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test_v3.db"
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


def _signup_and_add_keys(client: TestClient, username: str, email: str):
    r = client.post(
        "/api/auth/register",
        json={"username": username, "email": email, "password": "Password123!"},
    )
    assert r.status_code in (200, 201), r.text
    r2 = client.put(
        "/api/integrations",
        json={"gemini_api_key": "AIzaFakeGeminiKey123456", "deepgram_api_key": "dg_fake_key_123456"},
    )
    assert r2.status_code == 200, r2.text


def test_deepgram_curly_brace_sanitization_and_break_syntax_retry(monkeypatch):
    raw = "Here is code {x = 1; return y;} and valid pause. {pause:0.5s} Next {broken:tag} line."
    norm = deepgram_service.normalize_flux_pauses(raw)
    # Valid pause preserved, raw braces stripped
    assert "{pause:{duration_ms:500}}" in norm
    assert "{x" not in norm
    assert "{broken" not in norm

    calls: list[str] = []
    dummy_wav = _make_dummy_wav()

    class _FakeResp:
        def __init__(self, status_code: int, content: bytes = b"", text: str = ""):
            self.status_code = status_code
            self.content = content
            self.text = text
            self.headers = {}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None, json=None, **kwargs):
            txt = json["text"]
            calls.append(txt)
            if len(calls) == 1:
                return _FakeResp(400, text='{"err_code":"BREAK_SYNTAX_INVALID","err_msg":"bad break"}')
            return _FakeResp(200, content=dummy_wav)

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    import asyncio

    wav_out, _hdrs = asyncio.run(
        deepgram_service._synthesize_single_chunk(
            client=_FakeAsyncClient(),
            api_key="fake-key",
            chunk_text="Hello world. {pause:{duration_ms:500}} Welcome back.",
            voice_id="flux-cliff-en",
            speed=1.0,
            expressivity=None,
        )
    )
    assert wav_out == dummy_wav
    assert len(calls) == 2
    assert "{pause:" in calls[0]
    assert "{" not in calls[1] and "}" not in calls[1]


def test_subtitle_service_two_line_wrap_and_cues():
    long_line = (
        "This is a deliberately long sentence that should be wrapped cleanly into "
        "chunks of at most two lines per subtitle cue without overflowing."
    )
    chunks = subtitle_service.wrap_two_lines(long_line, max_chars_per_line=40)
    assert len(chunks) >= 2
    for ch in chunks:
        lines = ch.split("\n")
        assert len(lines) <= 2
        assert all(len(ln) <= 40 for ln in lines)

    cues = subtitle_service.build_proportional_cues(
        [{"start_sec": 0.0, "end_sec": 6.0, "text": long_line}],
        max_chars_per_line=40,
    )
    assert len(cues) == len(chunks)
    assert cues[0]["start_sec"] == 0.0
    assert abs(cues[-1]["end_sec"] - 6.0) < 0.05


def test_colab_500_synthesis_error_distinguished_from_disconnect(monkeypatch):
    from app.services import colab_worker_service

    class _FakeErrResp:
        status_code = 500
        text = '{"detail":"Colab worker synthesis error (RuntimeError): CUDA OOM"}'

        def json(self):
            return {"detail": "Colab worker synthesis error (RuntimeError): CUDA OOM"}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return _FakeErrResp()

    monkeypatch.setattr(colab_worker_service.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(colab_worker_service, "validate_worker_url", lambda u: u)

    import asyncio

    with pytest.raises(colab_worker_service.HTTPException) as exc_info:
        asyncio.run(
            colab_worker_service.synthesize_indextts(
                "https://fake.trycloudflare.com",
                "tok123",
                "Hello world",
                lang="EN",
            )
        )
    assert "HTTP 500" in exc_info.value.detail
    assert "CUDA OOM" in exc_info.value.detail
    assert "disconnected" not in exc_info.value.detail.lower()


def test_pipelined_pdf_order_and_subtitles_toggle(v3_ctx, monkeypatch):
    client, _SessionMaker, storage_dir = v3_ctx
    _signup_and_add_keys(client, "pdfpipe_user", "pdfpipe@gmail.com")

    from app.services import gemini_service, video_service

    r_up = client.post(
        "/api/pdf/projects",
        files={"file": ("three_pages.pdf", _make_sample_pdf_bytes(3), "application/pdf")},
        data={"title": "Three Page Book"},
    )
    assert r_up.status_code == 200, r_up.text
    project_id = r_up.json()["id"]

    async def fake_profile(**kwargs):
        return {
            "doc_type": "book",
            "title_guess": "Three Page Book",
            "language_hint": "en",
            "reading_order": "ltr",
            "narration_style_hint": "calm",
            "skip_pages": [],
        }

    async def fake_prepare(api_key, raw_text, page_number=0, **kwargs):
        return f"Narration for page {page_number}.", "clear", "script_ready", "gemini-mock", []

    async def fake_tts_detailed(api_key, script, page_number=0, **kwargs):
        return _make_dummy_wav(0.3), 0.3, {"dg-breaks-applied": "0"}

    built_clips: list[tuple[int, str]] = []

    async def fake_build_clip(
        page_jpeg: Path,
        wav_path: Path,
        clip_out_path: Path,
        work_dir: Path,
        silent_seconds: float = 2.0,
        subtitle_text: str = "",
    ):
        clip_out_path.parent.mkdir(parents=True, exist_ok=True)
        clip_out_path.write_bytes(b"FAKE_MP4_CLIP")
        built_clips.append((int(clip_out_path.stem.split("_")[1]), subtitle_text))
        return clip_out_path

    async def fake_concat(clip_paths: list[Path], final_mp4_path: Path, work_dir: Path) -> float:
        final_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        order = ",".join(p.stem for p in clip_paths)
        final_mp4_path.write_text(f"CONCAT:{order}", encoding="utf-8")
        return 0.9

    monkeypatch.setattr(gemini_service, "profile_document", fake_profile)
    monkeypatch.setattr(gemini_service, "prepare_page_narration", fake_prepare)
    monkeypatch.setattr(deepgram_service, "synthesize_deepgram_flux_detailed", fake_tts_detailed)
    monkeypatch.setattr(video_service, "build_page_clip", fake_build_clip)
    monkeypatch.setattr(video_service, "concat_page_clips", fake_concat)

    r_gen = client.post(
        f"/api/pdf/projects/{project_id}/generate",
        json={"tts_provider": "deepgram_flux", "include_subtitles": True, "force_regenerate": True},
    )
    assert r_gen.status_code == 202, r_gen.text

    st = None
    for _ in range(50):
        st = client.get(f"/api/pdf/projects/{project_id}/status").json()
        if st["state"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert st is not None and st["state"] == "completed", st
    assert len(built_clips) == 3
    assert all(sub != "" for _, sub in built_clips)

    final_mp4 = list(storage_dir.rglob("final.mp4"))[0]
    assert final_mp4.read_text(encoding="utf-8") == "CONCAT:page_0001,page_0002,page_0003"

    r_vtt = client.get(f"/api/pdf/projects/{project_id}/subtitles.vtt")
    assert r_vtt.status_code == 200
    assert "WEBVTT" in r_vtt.text
    assert "Narration for page 1." in r_vtt.text

    # Re-run with include_subtitles=False and confirm subtitle_text passed is empty
    built_clips.clear()
    r_gen2 = client.post(
        f"/api/pdf/projects/{project_id}/generate",
        json={"tts_provider": "deepgram_flux", "include_subtitles": False, "force_regenerate": True},
    )
    assert r_gen2.status_code == 202, r_gen2.text
    for _ in range(50):
        st = client.get(f"/api/pdf/projects/{project_id}/status").json()
        if st["state"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert st["state"] == "completed", st
    assert all(not sub for _, sub in built_clips)


def test_video_custom_time_range_validation_and_voices_catalog(v3_ctx, monkeypatch):
    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "videorange_user", "videorange@gmail.com")

    from app.services import dubbing_service

    monkeypatch.setattr(
        dubbing_service,
        "probe_video_metadata",
        lambda _p: {"duration_sec": 30.0, "width": 1280, "height": 720, "has_audio": True},
    )

    r_up = client.post(
        "/api/video/projects",
        files={"file": ("sample.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
        data={"title": "Range Test Clip"},
    )
    assert r_up.status_code == 200, r_up.text
    vid = r_up.json()["id"]

    # End <= Start -> 400
    r_bad1 = client.post(
        f"/api/video/projects/{vid}/generate",
        json={"tts_engine": "cloud_deepgram", "clip_start_sec": 15.0, "clip_end_sec": 10.0},
    )
    assert r_bad1.status_code == 400

    # End > Duration -> 400
    r_bad2 = client.post(
        f"/api/video/projects/{vid}/generate",
        json={"tts_engine": "cloud_deepgram", "clip_start_sec": 5.0, "clip_end_sec": 99.0},
    )
    assert r_bad2.status_code == 400

    # Voices catalog returns Deepgram only (Pocket TTS removed)
    r_cat = client.get("/api/voices/catalog")
    assert r_cat.status_code == 200
    engines = {e["id"]: e for e in r_cat.json()["engines"]}
    assert "local_pocket_tts" not in engines
    assert "cloud_deepgram" in engines
    assert engines["cloud_deepgram"]["name"] == "Deepgram"


def test_duplicate_upload_auto_rename(v3_ctx, monkeypatch):
    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "duprename_user", "duprename@gmail.com")

    from app.services import dubbing_service

    monkeypatch.setattr(
        dubbing_service,
        "probe_video_metadata",
        lambda _p: {"duration_sec": 10.0, "width": 1280, "height": 720, "has_audio": True},
    )

    # Duplicate PDF upload -> "doc", "doc (1)", "doc (2)"
    pdf_bytes = _make_sample_pdf_bytes(1)
    t_pdfs = [
        client.post(
            "/api/pdf/projects",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
            data={"title": "part_01"},
        ).json()["title"]
        for _ in range(3)
    ]
    assert t_pdfs == ["part_01", "part_01 (1)", "part_01 (2)"]

    # Duplicate Video upload -> "part_01", "part_01 (1)"
    t_vids = [
        client.post(
            "/api/video/projects",
            files={"file": ("part_01.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
        ).json()["title"]
        for _ in range(2)
    ]
    assert t_vids == ["part_01", "part_01 (1)"]


def test_direct_upload_bearer_token_and_secure_cookie_attrs(v3_ctx, monkeypatch):
    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "bearer_user", "bearer@gmail.com")

    # 1. Cookie-authenticated client requests upload token
    r_tok = client.get("/api/auth/upload-token")
    assert r_tok.status_code == 200, r_tok.text
    tok = r_tok.json()["token"]
    assert tok

    # 2. Simulate cross-origin direct upload without cookies (Bearer header only)
    client.cookies.clear()
    r_up = client.post(
        "/api/pdf/projects",
        headers={"Authorization": f"Bearer {tok}"},
        files={"file": ("direct.pdf", _make_sample_pdf_bytes(1), "application/pdf")},
        data={"title": "Direct Upload"},
    )
    assert r_up.status_code == 200, r_up.text
    assert r_up.json()["title"] == "Direct Upload"

    # 3. Verify COOKIE_SECURE=True sets SameSite=none + Secure
    from fastapi import Response
    from app.core import security

    monkeypatch.setattr(settings, "COOKIE_SECURE", True)
    resp = Response()
    security.set_session_cookie(resp, tok)
    set_cookie_hdr = resp.headers.get("set-cookie", "").lower()
    assert "samesite=none" in set_cookie_hdr
    assert "secure" in set_cookie_hdr


def test_cors_preflight_options_pdf_and_video(v3_ctx):
    from app.core.config import Settings

    s = Settings(CORS_ORIGINS='["https://example.com/", " http://localhost:3000/ "]')
    assert s.cors_origins_list == ["https://example.com", "http://localhost:3000"]

    client, _SessionMaker, _storage_dir = v3_ctx
    origin = "https://ai-dub-preview.vercel.app"
    for path in ("/api/pdf/projects", "/api/video/projects"):
        r_opt = client.options(
            path,
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert r_opt.status_code == 200, (path, r_opt.text)
        assert r_opt.headers.get("access-control-allow-origin") == origin
        assert r_opt.headers.get("access-control-allow-credentials") == "true"
