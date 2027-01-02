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
        quality: str = "balanced",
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
        json={"tts_engine": "colab_indextts", "clip_start_sec": 15.0, "clip_end_sec": 10.0},
    )
    assert r_bad1.status_code == 400

    # End > Duration -> 400
    r_bad2 = client.post(
        f"/api/video/projects/{vid}/generate",
        json={"tts_engine": "colab_indextts", "clip_start_sec": 5.0, "clip_end_sec": 99.0},
    )
    assert r_bad2.status_code == 400

    # Retired cloud_deepgram engine -> 422
    r_retired = client.post(
        f"/api/video/projects/{vid}/generate",
        json={"tts_engine": "cloud_deepgram"},
    )
    assert r_retired.status_code == 422

    # Voices catalog returns Deepgram only (Pocket TTS removed)
    r_cat = client.get("/api/voices/catalog")
    assert r_cat.status_code == 200
    engines = {e["id"]: e for e in r_cat.json()["engines"]}
    assert "local_pocket_tts" not in engines
    assert "cloud_deepgram" in engines
    assert engines["cloud_deepgram"]["name"] == "Deepgram Aura-2"
    assert "deepgram_flux" in engines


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


def test_pdf_3stage_counters_female_casting_subtitle_escape_and_eta(v3_ctx):
    from app.api.voices import DEEPGRAM_CATALOG
    from app.services import dubbing_service, job_queue as jq_mod

    # 1. Expanded Deepgram male & female voice roster
    males = [v for v in DEEPGRAM_CATALOG if v["gender"] == "male"]
    females = [v for v in DEEPGRAM_CATALOG if v["gender"] == "female"]
    assert len(males) >= 6 and len(females) >= 6

    # 2. Female voice casting never assigns a male voice
    profs = {
        "Speaker 0": {"median_f0_hz": 115.0, "inferred_gender": "male", "age_group": "adult"},
        "Speaker 1": {"median_f0_hz": 205.0, "inferred_gender": "female", "age_group": "young_adult"},
        "Speaker 2": {"median_f0_hz": 240.0, "inferred_gender": "female", "age_group": "teen"},
    }
    assigned = dubbing_service.assign_voices_from_profiles(profs)
    male_ids = {v["id"] for v in males}
    female_ids = {v["id"] for v in females}
    assert assigned["Speaker 0"]["voice_id"] in male_ids
    assert assigned["Speaker 1"]["voice_id"] in female_ids
    assert assigned["Speaker 2"]["voice_id"] in female_ids

    # 3. Subtitle filter escaping for special chars
    p = Path("C:/tmp/dir [1]/sub's,test.ass")
    flt = subtitle_service.ffmpeg_ass_filter(p)
    assert flt.startswith("ass=filename='")
    assert "\\:" in flt and "\\'" in flt and "\\[" in flt and "\\]" in flt and "\\," in flt

    # 4. Adaptive ETA keeps >= 5s finalizing buffer while processing
    q = jq_mod.SharedJobQueue()
    entry = q.enqueue("eta-test", "pdf", 12, lambda _e: None)
    entry.status = "processing"
    entry.started_at = 1.0
    q.update_progress("eta-test", 95, "Finalizing...")
    assert entry.eta_seconds >= 5

    # 5. PdfJobStatusOut & PdfProjectSummaryOut expose 3-stage counters
    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "cnt_user", "cnt@gmail.com")
    r_up = client.post(
        "/api/pdf/projects",
        files={"file": ("cnt.pdf", _make_sample_pdf_bytes(2), "application/pdf")},
        data={"title": "Counter Test"},
    )
    assert r_up.status_code == 200
    pid = r_up.json()["id"]
    st = client.get(f"/api/pdf/projects/{pid}/status").json()
    for field in ("scripts_done", "audio_done", "clips_done", "total_pages"):
        assert field in st
    summary = client.get("/api/pdf/projects").json()[0]
    for field in ("scripts_done", "audio_done", "clips_done", "total_pages"):
        assert field in summary


def test_pdf_and_video_project_rename_validation_and_ownership(v3_ctx, monkeypatch):
    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "rename_owner", "rename_owner@gmail.com")

    # 1. Create a PDF project
    r_pdf = client.post(
        "/api/pdf/projects",
        files={"file": ("doc.pdf", _make_sample_pdf_bytes(1), "application/pdf")},
        data={"title": "Original PDF"},
    )
    assert r_pdf.status_code == 200, r_pdf.text
    pdf_id = r_pdf.json()["id"]

    # Empty / whitespace-only title rejected with 422
    r_empty = client.patch(f"/api/pdf/projects/{pdf_id}", json={"title": "   "})
    assert r_empty.status_code == 422

    # Valid rename persists
    r_ok = client.patch(f"/api/pdf/projects/{pdf_id}", json={"title": "  Renamed PDF  "})
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json() == {"id": pdf_id, "title": "Renamed PDF"}
    assert client.get("/api/pdf/projects").json()[0]["title"] == "Renamed PDF"

    # 2. Create a Video project (stub ffprobe/poster)
    from app.services import dubbing_service

    monkeypatch.setattr(
        dubbing_service,
        "probe_video_metadata",
        lambda _p: {"duration_sec": 5.0, "width": 640, "height": 360, "fps": 24.0, "has_audio": True},
    )
    monkeypatch.setattr(dubbing_service, "generate_poster_jpeg", lambda _src, dst: dst.write_bytes(b"JPG"))

    r_vid = client.post(
        "/api/video/projects",
        files={"file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
        data={"title": "Original Video"},
    )
    assert r_vid.status_code == 200, r_vid.text
    vid_id = r_vid.json()["id"]

    # Empty / whitespace-only title rejected with 422
    r_v_empty = client.patch(f"/api/video/projects/{vid_id}", json={"title": ""})
    assert r_v_empty.status_code == 422

    # Valid rename persists
    r_v_ok = client.patch(f"/api/video/projects/{vid_id}", json={"title": "Renamed Video"})
    assert r_v_ok.status_code == 200, r_v_ok.text
    assert r_v_ok.json() == {"id": vid_id, "title": "Renamed Video"}
    assert client.get("/api/video/projects").json()[0]["title"] == "Renamed Video"

    # 3. Ownership check: another user cannot rename owner's projects
    client.post("/api/auth/logout")
    _signup_and_add_keys(client, "rename_other", "rename_other@gmail.com")
    r_other_pdf = client.patch(f"/api/pdf/projects/{pdf_id}", json={"title": "Hijacked"})
    assert r_other_pdf.status_code in (403, 404)
    r_other_vid = client.patch(f"/api/video/projects/{vid_id}", json={"title": "Hijacked"})
    assert r_other_vid.status_code in (403, 404)


def test_flux_voice_catalog_defaults_mapper_and_preview_cache(v3_ctx, monkeypatch):
    from app.api.voices import DEEPGRAM_CATALOG
    from app.services import deepgram_service

    # 1. Verified 32-voice Aura-2 roster (16 Female, 16 Male), default = aura-2-thalia-en
    assert len(DEEPGRAM_CATALOG) == 32
    assert len(deepgram_service.DEEPGRAM_FLUX_VOICES) == 32
    assert deepgram_service.DEFAULT_FLUX_VOICE == "aura-2-thalia-en"
    females = [v for v in DEEPGRAM_CATALOG if v["gender"] == "female"]
    males = [v for v in DEEPGRAM_CATALOG if v["gender"] == "male"]
    assert len(females) == 16 and len(males) == 16
    for v in DEEPGRAM_CATALOG:
        assert v["id"].startswith("aura-2-") and v["id"].endswith("-en")

    # 2. Legacy IDs map strictly to same-gender verified Aura-2 voices
    female_ids = {v["id"] for v in females}
    male_ids = {v["id"] for v in males}
    assert deepgram_service.resolve_flux_voice_id("flux-luna-en") in female_ids
    assert deepgram_service.resolve_flux_voice_id("aura-asteria-en") in female_ids
    assert deepgram_service.resolve_flux_voice_id("aura-2-thalia-en") in female_ids
    assert deepgram_service.resolve_flux_voice_id("flux-tanner-en") in male_ids
    assert deepgram_service.resolve_flux_voice_id("aura-orion-en") in male_ids
    assert deepgram_service.resolve_flux_voice_id("aura-2-apollo-en") in male_ids

    # 3. POST /api/voices/preview & GET /api/voices/sample/{voice_id} cache cleanly
    client, _SessionMaker, storage_dir = v3_ctx
    _signup_and_add_keys(client, "voice_prev_user", "voiceprev@gmail.com")

    from app.api import voices as voices_api

    monkeypatch.setattr(voices_api, "_public_voice_samples_dir", lambda: storage_dir / "empty_public_samples")

    synth_calls: list[tuple[str, float, int]] = []

    async def fake_mp3(api_key, script, voice_id="flux-sienna-en", speed=1.0, expressivity=0):
        synth_calls.append((voice_id, speed, expressivity))
        return b"ID3\x04\x00\x00\x00\x00\x00\x00FAKE_MP3_BYTES_" + b"x" * 200

    monkeypatch.setattr(deepgram_service, "synthesize_deepgram_flux_mp3", fake_mp3)

    # Uncached sample returns 404 before first preview
    r_missing = client.get("/api/voices/sample/flux-sienna-en")
    assert r_missing.status_code == 404

    # First preview synthesizes and caches default MP3
    r_prev1 = client.post(
        "/api/voices/preview",
        json={"voice_id": "flux-sienna-en", "speed": 1.0, "expressivity": 0},
    )
    assert r_prev1.status_code == 200, r_prev1.text
    assert r_prev1.headers.get("content-type", "").startswith("audio/mpeg")
    assert len(synth_calls) == 1

    # Second default preview & GET /api/voices/sample/{voice_id} hit disk cache (zero extra synth calls)
    r_prev2 = client.post(
        "/api/voices/preview",
        json={"voice_id": "flux-sienna-en", "speed": 1.0, "expressivity": 0},
    )
    assert r_prev2.status_code == 200
    assert len(synth_calls) == 1

    r_sample = client.get("/api/voices/sample/flux-sienna-en")
    assert r_sample.status_code == 200
    assert r_sample.headers.get("content-type", "").startswith("audio/mpeg")

    # Custom speed/expressivity uses separate hash cache
    r_custom = client.post(
        "/api/voices/preview",
        json={"voice_id": "flux-jordan-en", "speed": 1.15, "expressivity": 1},
    )
    assert r_custom.status_code == 200
    assert len(synth_calls) == 2
    assert synth_calls[1] == ("aura-2-apollo-en", 1.15, 1)


def test_pdf_quality_presets_audio_hash_cache_temp_cleanup_and_queueing(v3_ctx, monkeypatch):
    import os
    import time
    from app.schemas.pdf import GenerateVideoRequest
    from app.services import deepgram_service, storage_service, video_service
    from app.services.job_queue import SharedJobQueue

    # 1. Quality preset validation & defaults
    req_default = GenerateVideoRequest()
    assert req_default.quality == "crisp"
    for q in ("draft", "balanced", "crisp"):
        req_q = GenerateVideoRequest(quality=q)
        cfg = video_service.get_quality_preset(req_q.quality)
        assert int(cfg["max_long_side"]) >= 1152
        assert int(cfg["crf"]) in (18, 19, 22, 27)

    # 2. Audio hash cache reuse + temp clip & stale temp cleanup
    client, _SessionMaker, storage_dir = v3_ctx
    uid = "00000000-0000-0000-0000-000000000001"
    pid = "00000000-0000-0000-0000-000000000002"
    h1 = deepgram_service.compute_tts_cache_key("Hello world.", "flux-sienna-en", 1.0, 0)
    h2 = deepgram_service.compute_tts_cache_key("Hello world.", "flux-sienna-en", 1.15, 0)
    assert h1 != h2

    storage_service.save_page_audio(uid, pid, 1, _make_dummy_wav(0.2), content_hash=h1)
    assert storage_service.get_cached_page_audio_by_hash(uid, pid, 1, h1) is not None
    assert storage_service.get_cached_page_audio_by_hash(uid, pid, 1, h2) is None

    clip_p = storage_service.get_page_clip_path(uid, pid, 1, must_exist=False)
    clip_p.write_bytes(b"TEMP_CLIP")
    assert clip_p.is_file()
    storage_service.cleanup_pdf_clips(uid, pid)
    assert not clip_p.parent.exists()

    stale_work = storage_dir / "users" / uid / "projects" / pid / "work"
    stale_work.mkdir(parents=True, exist_ok=True)
    (stale_work / "frame.jpg").write_bytes(b"123")
    old_ts = time.time() - 7200
    os.utime(stale_work, (old_ts, old_ts))
    removed = storage_service.cleanup_stale_temp_dirs(max_age_seconds=3600)
    assert removed >= 1
    assert not stale_work.exists()

    # 3. Single-concurrency SharedJobQueue enforces max 1 active heavy job
    q = SharedJobQueue()
    e1 = q.enqueue("job-1", "pdf", 10, lambda _e: None)
    e2 = q.enqueue("job-2", "pdf", 10, lambda _e: None)
    assert e1.status == "pending"
    assert e2.status == "pending"
    assert q.get_status("job-1")["queue_position"] == 1
    assert q.get_status("job-2")["queue_position"] == 2


def test_per_page_tts_fault_isolation_and_retry_failed_endpoint(v3_ctx, monkeypatch):
    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "fault_iso_user", "faultiso@gmail.com")

    from app.core.config import settings
    from app.services import deepgram_service, gemini_service, video_service

    # Concurrency clamped 1..15
    assert 1 <= settings.effective_deepgram_tts_concurrency <= 15

    r_up = client.post(
        "/api/pdf/projects",
        files={"file": ("three_pages.pdf", _make_sample_pdf_bytes(3), "application/pdf")},
        data={"title": "Fault Isolation Book"},
    )
    assert r_up.status_code == 200, r_up.text
    pid = r_up.json()["id"]

    async def fake_profile(**kwargs):
        return {
            "doc_type": "book",
            "title_guess": "Fault Isolation Book",
            "language_hint": "en",
            "reading_order": "ltr",
            "narration_style_hint": "calm",
            "skip_pages": [],
        }

    async def fake_prepare(api_key, raw_text, page_number=0, **kwargs):
        return f"Page {page_number} script.", "clear", "script_ready", "gemini-mock", []

    fail_page_2 = True
    tts_calls: list[int] = []

    async def fake_tts(api_key, script, page_number=0, **kwargs):
        tts_calls.append(page_number)
        if page_number == 2 and fail_page_2:
            raise RuntimeError("Simulated Deepgram page 2 failure")
        return _make_dummy_wav(0.25), 0.25, {"dg-breaks-applied": "0"}

    async def fake_build_clip(
        page_jpeg: bytes,
        wav_path: Path,
        clip_out_path: Path,
        work_dir: Path,
        silent_seconds: float = 2.0,
        subtitle_text: str = "",
        quality: str = "balanced",
    ):
        clip_out_path.parent.mkdir(parents=True, exist_ok=True)
        clip_out_path.write_bytes(b"FAKE_MP4")
        return 0.25

    async def fake_concat(clip_paths: list[Path], final_mp4_path: Path, work_dir: Path) -> float:
        final_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        final_mp4_path.write_text(",".join(p.stem for p in clip_paths), encoding="utf-8")
        return 0.5

    monkeypatch.setattr(gemini_service, "profile_document", fake_profile)
    monkeypatch.setattr(gemini_service, "prepare_page_narration", fake_prepare)
    monkeypatch.setattr(deepgram_service, "synthesize_deepgram_flux_detailed", fake_tts)
    monkeypatch.setattr(video_service, "build_page_clip", fake_build_clip)
    monkeypatch.setattr(video_service, "concat_page_clips", fake_concat)

    r_gen = client.post(f"/api/pdf/projects/{pid}/generate", json={"include_subtitles": False})
    assert r_gen.status_code == 202, r_gen.text

    import time

    for _ in range(40):
        st = client.get(f"/api/pdf/projects/{pid}/status").json()
        if st["state"] != "running":
            break
        time.sleep(0.05)

    st = client.get(f"/api/pdf/projects/{pid}/status").json()
    assert st["state"] == "completed"
    assert st["video_ready"] is True
    assert st["failed_pages"] == [2]

    # Retry failed pages only -> re-runs page 2 without re-synthesizing pages 1 & 3
    fail_page_2 = False
    tts_calls.clear()
    r_retry = client.post(f"/api/pdf/projects/{pid}/retry-failed", json={"include_subtitles": False})
    assert r_retry.status_code == 202, r_retry.text

    for _ in range(40):
        st2 = client.get(f"/api/pdf/projects/{pid}/status").json()
        if st2["state"] != "running":
            break
        time.sleep(0.05)

    st2 = client.get(f"/api/pdf/projects/{pid}/status").json()
    assert st2["state"] == "completed"
    assert st2["failed_pages"] == []
    assert tts_calls == [2]


def test_nul_byte_sanitization_before_db_persistence(v3_ctx, tmp_path):
    import pymupdf
    from app.core.database import sanitize_db_text, sanitize_db_value
    from app.api.pdf import _upsert_page_meta_segment
    from app.models.entities import PdfPage
    from app.services import pdf_service

    # 1. Recursive sanitizer strips \x00 from strings, lists, dicts
    assert sanitize_db_text("abc\x00def\x00") == "abcdef"
    cleaned = sanitize_db_value({"a": "x\x00y", "b": ["1\x002", {"k\x00": "v\x00"}]})
    assert cleaned == {"a": "xy", "b": ["12", {"k": "v"}]}

    # 2. PDF extraction strips \x00
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 72), "Hello\x00World PDF Text")
    pdf_p = tmp_path / "nul_test.pdf"
    doc.save(str(pdf_p))
    extracted, _, _ = pdf_service.extract_page_text(pdf_p, 1)
    assert "\x00" not in extracted

    # 3. DB persistence strips \x00 on ScriptSegment & PdfPage
    client, SessionMaker, _ = v3_ctx
    with SessionMaker() as db:
        seg = _upsert_page_meta_segment(
            db,
            "00000000-0000-0000-0000-000000000099",
            1,
            emotion_style='{"skip_reason":"bad\x00text"}',
            voice_id="flux-sienna-en\x00",
            last_prompt="err\x00msg",
        )
        pg = PdfPage(
            project_id="00000000-0000-0000-0000-000000000099",
            page_number=1,
            raw_text=sanitize_db_text("raw\x00text"),
            narration_script=sanitize_db_text("script\x00text"),
            status="script_ready",
        )
        db.add(pg)
        db.commit()
        assert "\x00" not in (seg.emotion_style or "")
        assert "\x00" not in (seg.voice_id or "")
        assert "\x00" not in (seg.source_text or "")
        assert "\x00" not in (pg.raw_text or "")
        assert "\x00" not in (pg.narration_script or "")


def test_aspect_framing_crisp_defaults_region_cap_and_perf_telemetry(v3_ctx, monkeypatch, capsys):
    from app.core.config import Settings
    from app.schemas.pdf import GenerateVideoRequest
    from app.services import deepgram_service, gemini_service, video_service

    # 1. Crisp + auto framing defaults and aspect-aware canvas dimensions (constrained vs local)
    req_def = GenerateVideoRequest()
    assert req_def.quality == "crisp"
    assert req_def.framing == "auto"
    assert video_service.get_quality_preset("crisp")["crf"] in ("18", "19")
    assert video_service.get_quality_preset("master")["crf"] == "16"
    assert video_service.resolve_canvas_dimensions(595.0, 842.0, "auto", local_mode=False) == (720, 1080)
    assert video_service.resolve_canvas_dimensions(595.0, 842.0, "auto", local_mode=True) == (1080, 1620)
    assert video_service.resolve_canvas_dimensions(1280.0, 720.0, "auto", local_mode=False) == (1280, 720)
    assert video_service.resolve_canvas_dimensions(1280.0, 720.0, "auto", local_mode=True) == (1920, 1080)
    assert video_service.resolve_canvas_dimensions(595.0, 842.0, "16:9", local_mode=False) == (1280, 720)

    # 2. Regional concurrency cap <= 4
    s_reg = Settings(DEEPGRAM_REGION="regional", DEEPGRAM_TTS_CONCURRENCY=5)
    assert s_reg.effective_deepgram_tts_concurrency == 4
    s_glob = Settings(DEEPGRAM_REGION="global", DEEPGRAM_TTS_CONCURRENCY=5)
    assert s_glob.effective_deepgram_tts_concurrency == 5

    # 3. [PDF_PERF] telemetry includes gemini_fallbacks and gemini_retries
    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "perf_user", "perf@gmail.com")

    r_up = client.post(
        "/api/pdf/projects",
        files={"file": ("perf.pdf", _make_sample_pdf_bytes(1), "application/pdf")},
        data={"title": "Perf Telemetry"},
    )
    assert r_up.status_code == 200
    pid = r_up.json()["id"]

    async def fake_profile(**kwargs):
        return {
            "doc_type": "book",
            "title_guess": "Perf Telemetry",
            "language_hint": "en",
            "reading_order": "ltr",
            "narration_style_hint": "calm",
            "skip_pages": [],
        }

    async def fake_prepare(api_key, raw_text, page_number=0, **kwargs):
        return (
            "Narration line.",
            "clear",
            "script_ready",
            "gemini-fallback-model",
            [{"model": "primary", "status": "fallback", "reason": "HTTP 429 quota"}],
        )

    async def fake_tts(api_key, script, page_number=0, **kwargs):
        return _make_dummy_wav(0.2), 0.2, {"dg-breaks-applied": "0"}

    async def fake_build_clip(
        page_image_bytes: bytes,
        wav_path: Path,
        clip_out_path: Path,
        work_dir: Path,
        silent_seconds: float = 2.0,
        subtitle_text: str = "",
        quality: str = "crisp",
        canvas_width: int = 1280,
        canvas_height: int = 720,
    ):
        clip_out_path.parent.mkdir(parents=True, exist_ok=True)
        clip_out_path.write_bytes(b"FAKE_MP4")
        return 0.2

    async def fake_concat(clip_paths: list[Path], final_mp4_path: Path, work_dir: Path) -> float:
        final_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        final_mp4_path.write_text("OK", encoding="utf-8")
        return 0.2

    monkeypatch.setattr(gemini_service, "profile_document", fake_profile)
    monkeypatch.setattr(gemini_service, "prepare_page_narration", fake_prepare)
    monkeypatch.setattr(deepgram_service, "synthesize_deepgram_flux_detailed", fake_tts)
    monkeypatch.setattr(video_service, "build_page_clip", fake_build_clip)
    monkeypatch.setattr(video_service, "concat_page_clips", fake_concat)

    r_gen = client.post(f"/api/pdf/projects/{pid}/generate", json={"include_subtitles": False})
    assert r_gen.status_code == 202

    import time

    for _ in range(40):
        st = client.get(f"/api/pdf/projects/{pid}/status").json()
        if st["state"] != "running":
            break
        time.sleep(0.05)

    captured = capsys.readouterr().out
    assert "[PDF_PERF]" in captured
    assert "gemini_fallbacks=1" in captured
    assert "gemini_retries=1" in captured


def test_clip_worker_failure_and_cancellation_no_unretrieved_exception(v3_ctx, monkeypatch):
    from fastapi import HTTPException
    from app.services import deepgram_service, gemini_service, video_service

    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "clip_fail_user", "clipfail@gmail.com")

    r_up = client.post(
        "/api/pdf/projects",
        files={"file": ("clip_fail.pdf", _make_sample_pdf_bytes(1), "application/pdf")},
        data={"title": "Clip Fail Test"},
    )
    assert r_up.status_code == 200
    pid = r_up.json()["id"]

    async def fake_profile(**kwargs):
        return {
            "doc_type": "book",
            "title_guess": "Clip Fail Test",
            "language_hint": "en",
            "reading_order": "ltr",
            "narration_style_hint": "calm",
            "skip_pages": [],
        }

    async def fake_prepare(api_key, raw_text, page_number=0, **kwargs):
        return "Page 1 text.", "clear", "script_ready", "gemini-mock", []

    async def fake_tts(api_key, script, page_number=0, **kwargs):
        return _make_dummy_wav(0.2), 0.2, {"dg-breaks-applied": "0"}

    async def fake_build_clip_fail(*args, **kwargs):
        raise HTTPException(status_code=500, detail="FFmpeg clip build failed: Cannot open output")

    monkeypatch.setattr(gemini_service, "profile_document", fake_profile)
    monkeypatch.setattr(gemini_service, "prepare_page_narration", fake_prepare)
    monkeypatch.setattr(deepgram_service, "synthesize_deepgram_flux_detailed", fake_tts)
    monkeypatch.setattr(video_service, "build_page_clip", fake_build_clip_fail)

    r_gen = client.post(f"/api/pdf/projects/{pid}/generate", json={"include_subtitles": False})
    assert r_gen.status_code == 202

    import time

    for _ in range(40):
        st = client.get(f"/api/pdf/projects/{pid}/status").json()
        if st["state"] != "running":
            break
        time.sleep(0.05)

    st = client.get(f"/api/pdf/projects/{pid}/status").json()
    assert st["state"] == "failed"
    assert st["video_ready"] is False
    assert st["failed_pages"] == [1]

    # Verify FFmpeg error extractor surfaces real errors without banner noise
    banner_err = "ffmpeg version 6.0\n  built with gcc\n[libx264 @ 0x1] Error initializing output stream"
    assert "Error initializing output stream" in video_service._extract_ffmpeg_error(banner_err)


def test_local_ffmpeg_workers_and_script_clip_caches(v3_ctx, tmp_path):
    from app.core.config import Settings
    from app.services import storage_service

    # 1. Local FFmpeg worker scaling (constrained=1, local=1..4)
    s_const = Settings(DEMO_LOCAL_MODE=False, LOCAL_FFMPEG_WORKERS=3)
    assert s_const.effective_ffmpeg_workers == 1
    s_loc = Settings(DEMO_LOCAL_MODE=True, LOCAL_FFMPEG_WORKERS=3)
    assert s_loc.effective_ffmpeg_workers == 3

    # 2. Persistent script & clip caches
    _client, _SessionMaker, _storage_dir = v3_ctx
    uid = "00000000-0000-0000-0000-000000000011"
    pid = "00000000-0000-0000-0000-000000000012"

    f = tmp_path / "sample.bin"
    f.write_bytes(b"hello-cache")
    h = storage_service.compute_file_sha256(f)
    assert len(h) == 64

    storage_service.save_cached_script_by_hash(
        uid,
        pid,
        1,
        h,
        {"script": "Cached script.", "status": "script_ready", "model_used": "m1", "skipped": False, "skip_reason": None},
    )
    hit_s = storage_service.get_cached_script_by_hash(uid, pid, 1, h)
    assert hit_s is not None and hit_s["script"] == "Cached script."
    assert storage_service.get_cached_script_by_hash(uid, pid, 1, "differenthash") is None

    clip_src = tmp_path / "clip.mp4"
    clip_src.write_bytes(b"MP4DATA" * 60)
    storage_service.save_cached_clip_by_hash(uid, pid, 1, h, clip_src)
    hit_c = storage_service.get_cached_clip_by_hash(uid, pid, 1, h)
    assert hit_c is not None and hit_c.is_file()
    assert storage_service.get_cached_clip_by_hash(uid, pid, 1, "differenthash") is None


def test_opt_in_local_sqlite_fallback_on_operational_error(monkeypatch, tmp_path):
    from sqlalchemy.exc import OperationalError
    from app.core import config, database

    class _FakeDialect:
        name = "postgresql"

    class _FakePgEngine:
        dialect = _FakeDialect()

    orig_engine = database.engine
    orig_session_bind = database.SessionLocal.kw.get("bind")
    fallback_sqlite = tmp_path / "fallback_demo.db"

    def _boom(_eng):
        raise OperationalError("SELECT 1", {}, Exception("getaddrinfo failed"))

    monkeypatch.setattr(database, "ensure_schema_columns", _boom)
    monkeypatch.setattr(config.settings, "DEMO_LOCAL_MODE", False)
    monkeypatch.setattr(config.settings, "LOCAL_DB_FALLBACK", False)

    # 1. Default (opt-in off) must re-raise OperationalError
    with pytest.raises(OperationalError):
        database.init_db_with_fallback(_FakePgEngine())

    # 2. Opt-in enabled (DEMO_LOCAL_MODE=1 & LOCAL_DB_FALLBACK=1) falls back cleanly to SQLite
    real_ensure = database.ensure_schema_columns

    def _ensure_sqlite_only(eng):
        if getattr(getattr(eng, "dialect", None), "name", "") == "postgresql":
            raise OperationalError("SELECT 1", {}, Exception("getaddrinfo failed"))
        from app.models.entities import Base

        Base.metadata.create_all(bind=eng)
        return []

    monkeypatch.setattr(database, "ensure_schema_columns", _ensure_sqlite_only)
    monkeypatch.setattr(config.settings, "DEMO_LOCAL_MODE", True)
    monkeypatch.setattr(config.settings, "LOCAL_DB_FALLBACK", True)
    monkeypatch.setattr(config.settings, "LOCAL_SQLITE_PATH", str(fallback_sqlite))

    try:
        new_eng, used_fallback = database.init_db_with_fallback(_FakePgEngine())
        assert used_fallback is True
        assert new_eng.dialect.name == "sqlite"
        assert fallback_sqlite.exists()
    finally:
        database.engine = orig_engine
        if orig_session_bind is not None:
            database.SessionLocal.configure(bind=orig_session_bind)
        monkeypatch.setattr(database, "ensure_schema_columns", real_ensure)


def test_audio_tools_tts_stt_and_sqlite_wal_mode(v3_ctx, tmp_path, monkeypatch):
    from sqlalchemy import text
    from app.core import config, database
    from app.services import deepgram_service

    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "audio_tools_user", "audiotools@gmail.com")

    # 1. USE_LOCAL_SQLITE=1 forces sqlite:/// directly and enables WAL mode
    sqlite_file = tmp_path / "wal_check.db"
    monkeypatch.setattr(config.settings, "USE_LOCAL_SQLITE", True)
    monkeypatch.setattr(config.settings, "LOCAL_SQLITE_PATH", str(sqlite_file))
    assert config.settings.effective_database_url.startswith("sqlite:///")

    wal_eng = database.create_db_engine(config.settings.effective_database_url)
    with wal_eng.connect() as conn:
        mode = conn.execute(text("PRAGMA journal_mode")).scalar()
        assert str(mode).lower() == "wal"
    wal_eng.dispose()

    # 2. POST /api/audio/tts returns audio/wav and audio/mpeg
    dummy_wav = _make_dummy_wav(0.4)

    async def fake_dg_tts(api_key, script, voice_id="aura-2-thalia-en", **kwargs):
        return dummy_wav, 0.4, {}

    tts_calls = []

    async def fake_dg_tts(api_key, script, voice_id="aura-2-thalia-en", **kwargs):
        tts_calls.append((voice_id, kwargs.get("expressivity"), kwargs.get("allow_raw_flux")))
        return dummy_wav, 0.4, {}

    monkeypatch.setattr(deepgram_service, "synthesize_deepgram_flux_detailed", fake_dg_tts)
    r_wav = client.post(
        "/api/audio/tts",
        json={"text": "Hello Aura 2.", "voice_id": "aura-2-thalia-en", "engine": "aura-2", "speed": 1.0, "format": "wav"},
    )
    assert r_wav.status_code == 200
    assert r_wav.headers["content-type"].startswith("audio/wav")

    r_flux = client.post(
        "/api/audio/tts",
        json={"text": "Hello Flux.", "voice_id": "flux-sienna-en", "engine": "flux", "expressivity": 2, "speed": 1.0, "format": "wav"},
    )
    assert r_flux.status_code == 200
    assert tts_calls[-1] == ("flux-sienna-en", 2, True)

    # 3. Reject empty Colab URL/token on PUT /api/integrations and verify explicit User-Agent headers
    r_empty_url = client.put("/api/integrations", json={"indextts_url": "   "})
    assert r_empty_url.status_code == 400
    r_empty_tok = client.put("/api/integrations", json={"indextts_token": "   "})
    assert r_empty_tok.status_code == 400

    import json as _json
    from pathlib import Path as _P
    nb_txt = (_P(__file__).resolve().parents[2] / "colab-worker" / "index_tts2_worker.ipynb").read_text(encoding="utf-8")
    nb_obj = _json.loads(nb_txt)
    cell2 = "".join(nb_obj["cells"][3]["source"])
    assert "ai-dub-colab-worker/1.0" in cell2 and "--protocol" in cell2
    cw_src = (_P(__file__).resolve().parents[1] / "app" / "services" / "colab_worker_service.py").read_text(encoding="utf-8")
    assert "ai-dub-backend/1.0" in cw_src

    # 3. POST /api/audio/stt returns transcript + srt + vtt + txt
    async def fake_nova3(api_key, audio_bytes, **kwargs):
        return {
            "transcript": "Hello world.",
            "utterances": [{"speaker": 0, "start": 0.0, "end": 1.0, "text": "Hello world.", "language": "en"}],
            "srt": "1\n00:00:00,000 --> 00:00:01,000\n[Speaker 0] Hello world.\n",
            "vtt": "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n[Speaker 0] Hello world.\n",
            "txt": "[00:00] Speaker 0: Hello world.",
        }

    monkeypatch.setattr(deepgram_service, "transcribe_nova3", fake_nova3)
    r_stt = client.post(
        "/api/audio/stt",
        files={"file": ("sample.wav", dummy_wav, "audio/wav")},
        data={"diarize": "true", "language": "multi"},
    )
    assert r_stt.status_code == 200, r_stt.text
    body = r_stt.json()
    assert body["transcript"] == "Hello world."
    assert "WEBVTT" in body["vtt"]
    assert "Hello world." in body["srt"]


def test_pdf_cancel_no_nameerror_and_ffmpeg_threads1_retry(v3_ctx, tmp_path, monkeypatch):
    from app.services import video_service

    client, _SessionMaker, _storage_dir = v3_ctx
    _signup_and_add_keys(client, "cancel_user", "canceluser@gmail.com")

    # 1. POST /api/pdf/projects/{id}/cancel returns 200 (no _get_project_state NameError)
    r_up = client.post(
        "/api/pdf/projects",
        files={"file": ("cancel.pdf", _make_sample_pdf_bytes(2), "application/pdf")},
        data={"title": "Cancel Test PDF"},
    )
    assert r_up.status_code == 200, r_up.text
    pid = r_up.json()["id"]

    r_can = client.post(f"/api/pdf/projects/{pid}/cancel")
    assert r_can.status_code == 200, r_can.text

    # 2. _extract_ffmpeg_error includes exit code when stderr is empty
    assert "exit" in video_service._extract_ffmpeg_error("", returncode=1).lower()

    # 3. _build_page_clip_sync retries with -threads 1 on initial multi-thread failure
    calls = []

    def fake_run(cmd):
        calls.append(list(cmd))
        if len(calls) == 1:
            return 1, "Simulated multi-thread failure"
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"FAKE_MP4")
        return 0, ""

    monkeypatch.setattr(video_service, "_run_subprocess_sync", fake_run)
    monkeypatch.setattr(video_service, "probe_media_duration", lambda _p: 2.0)
    monkeypatch.setattr(video_service.settings, "DEMO_LOCAL_MODE", True)

    clip_out = tmp_path / "retry_clip.mp4"
    dur = video_service._build_page_clip_sync(
        page_image_bytes=b"\x89PNG\r\n\x1a\n",
        wav_path=None,
        clip_out_path=clip_out,
        work_dir=tmp_path,
        silent_seconds=2.0,
    )
    assert dur == 2.0 and len(calls) == 2
    idx1 = calls[0].index("-threads")
    idx2 = calls[1].index("-threads")
    assert calls[0][idx1 + 1] == "2" and calls[1][idx2 + 1] == "1"


def test_list_video_projects_auth_and_200(v3_ctx, monkeypatch):
    client, _SessionMaker, _storage_dir = v3_ctx

    # 1. Unauthenticated request returns 401
    r_unauth = client.get("/api/video/projects")
    assert r_unauth.status_code == 401, r_unauth.text

    # 2. Authenticated user gets 200 OK (empty list, then uploaded project)
    _signup_and_add_keys(client, "vidlist_user", "vidlist@gmail.com")
    r_empty = client.get("/api/video/projects")
    assert r_empty.status_code == 200, r_empty.text
    assert r_empty.json() == []

    from app.services import dubbing_service

    monkeypatch.setattr(
        dubbing_service,
        "probe_video_metadata",
        lambda _p: {"duration_sec": 8.0, "width": 1280, "height": 720, "has_audio": True},
    )
    r_up = client.post(
        "/api/video/projects",
        files={"file": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
        data={"title": "Clip One"},
    )
    assert r_up.status_code == 200, r_up.text
    r_list = client.get("/api/video/projects")
    assert r_list.status_code == 200, r_list.text
    assert len(r_list.json()) == 1
    assert r_list.json()[0]["title"] == "Clip One"


def test_list_video_projects_prod_env_no_colab(v3_ctx, monkeypatch):
    client, _SessionMaker, _storage_dir = v3_ctx
    from app.core.config import settings

    monkeypatch.setattr(settings, "DEMO_LOCAL_MODE", False)
    _signup_and_add_keys(client, "prod_vid_user", "prodvid@gmail.com")

    r_empty = client.get("/api/video/projects")
    assert r_empty.status_code == 200, r_empty.text
    assert r_empty.json() == []


def test_pdf_generate_persists_processing_and_completed_at(v3_ctx, monkeypatch):
    client, SessionMaker, _storage_dir = v3_ctx
    from app.models.entities import Project
    from app.services.job_queue import QueuedJobEntry, job_queue

    _signup_and_add_keys(client, "pdf_prog_user", "pdfprog@gmail.com")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Page 1 text for progress verification.")
    pdf_bytes = doc.tobytes()
    r_up = client.post(
        "/api/pdf/projects",
        files={"file": ("prog.pdf", pdf_bytes, "application/pdf")},
        data={"title": "Progress Test PDF"},
    )
    assert r_up.status_code == 200, r_up.text
    pid = r_up.json()["id"]
    assert r_up.json()["completed_at"] is None

    def fake_enqueue(project_id, job_type, initial_eta_seconds, coro_factory, on_cancel_cb=None):
        entry = QueuedJobEntry(
            project_id=project_id,
            job_type=job_type,
            initial_eta_seconds=initial_eta_seconds,
            coro_factory=coro_factory,
            on_cancel_cb=on_cancel_cb,
        )
        job_queue._entries[project_id] = entry
        return entry

    monkeypatch.setattr(job_queue, "enqueue", fake_enqueue)
    r_gen = client.post(f"/api/pdf/projects/{pid}/generate", json={"start_page": 1, "end_page": 1})
    assert r_gen.status_code == 202, r_gen.text

    with SessionMaker() as sess:
        proj = sess.query(Project).filter(Project.id == pid).first()
        assert proj is not None
        assert proj.status == "processing"
        assert proj.completed_at is None

    r_list = client.get("/api/pdf/projects")
    assert r_list.status_code == 200, r_list.text
    row = next(x for x in r_list.json() if x["id"] == pid)
    assert row["status"] == "processing"
    assert row["queue_status"] == "pending"
    assert row["completed_at"] is None


def test_ephemeral_storage_missing_does_not_404_lists_or_delete(v3_ctx, monkeypatch):
    client, SessionMaker, storage_dir = v3_ctx
    from app.models.entities import PdfPage, Project
    from app.services import dubbing_service

    _signup_and_add_keys(client, "eph_user", "eph@gmail.com")

    monkeypatch.setattr(
        dubbing_service,
        "probe_video_metadata",
        lambda _p: {"duration_sec": 12.0, "width": 1280, "height": 720, "has_audio": True},
    )
    r_vup = client.post(
        "/api/video/projects",
        files={"file": ("eph_clip.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
        data={"title": "Ephemeral Video"},
    )
    assert r_vup.status_code == 200, r_vup.text
    vid = r_vup.json()["id"]

    # Simulate Render ephemeral wipe: delete all files for the video project on disk
    import shutil
    for p_dir in (storage_dir / "users").glob(f"*/projects/{vid}"):
        shutil.rmtree(p_dir, ignore_errors=True)

    r_vlist = client.get("/api/video/projects")
    assert r_vlist.status_code == 200, r_vlist.text
    v_rows = [x for x in r_vlist.json() if x["id"] == vid]
    assert len(v_rows) == 1
    assert v_rows[0]["video_ready"] is False

    r_vdel = client.delete(f"/api/video/projects/{vid}")
    assert r_vdel.status_code == 200, r_vdel.text
    assert r_vdel.json() == {"deleted": True}

    # PDF project with persisted pdf_pages rows and missing disk PDF
    doc = pymupdf.open()
    for i in range(1, 4):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i}")
    r_pup = client.post(
        "/api/pdf/projects",
        files={"file": ("eph.pdf", doc.tobytes(), "application/pdf")},
        data={"title": "Ephemeral PDF"},
    )
    assert r_pup.status_code == 200, r_pup.text
    pid = r_pup.json()["id"]

    with SessionMaker() as sess:
        for i in range(1, 4):
            sess.add(PdfPage(project_id=pid, page_number=i, status="ready", audio_url=f"/tmp/p{i}.wav"))
        proj = sess.query(Project).filter(Project.id == pid).first()
        proj.status = "processing"
        sess.commit()

    for p_dir in (storage_dir / "users").glob(f"*/projects/{pid}"):
        shutil.rmtree(p_dir, ignore_errors=True)

    r_plist = client.get("/api/pdf/projects")
    assert r_plist.status_code == 200, r_plist.text
    p_rows = [x for x in r_plist.json() if x["id"] == pid]
    assert len(p_rows) == 1
    assert p_rows[0]["page_count"] == 3
    assert p_rows[0]["generated_pages_count"] == 3
    assert p_rows[0]["queue_status"] == "cancelled"

    r_pdel = client.delete(f"/api/pdf/projects/{pid}")
    assert r_pdel.status_code == 200, r_pdel.text
    assert r_pdel.json() == {"deleted": True}




