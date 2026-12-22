"""Phase 2 smoke test suite (Auth, AES-256-GCM BYOK Vault, SSRF Guard, Usage Isolation)."""

import base64
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ["MASTER_ENCRYPTION_KEY"] = base64.b64encode(os.urandom(32)).decode("ascii")
os.environ["SKIP_STARTUP_SCHEMA_SYNC"] = "1"
os.environ["JWT_SECRET"] = "test-jwt-secret-phase2"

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
from app.models import Base, UsageLog, User, UserIntegration  # noqa: E402


@pytest.fixture()
def test_ctx(tmp_path: Path):
    db_file = tmp_path / "test_phase2.db"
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
        yield client, TestingSessionLocal
    app.dependency_overrides.clear()
    engine.dispose()


def test_health_and_unauthenticated_guard(test_ctx):
    client, _ = test_ctx
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["database"] == "connected"

    r_unauth = client.get("/api/integrations")
    assert r_unauth.status_code == 401


def test_auth_lifecycle_and_byok_encryption(test_ctx):
    client, SessionMaker = test_ctx

    # Register
    r1 = client.post(
        "/api/auth/register",
        json={"username": "alice", "email": "alice@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, r1)
    assert r1.status_code == 200
    assert r1.json()["role"] == "owner"
    assert r1.json()["cloud_ai_ready"] is False

    # Duplicate register -> 409
    r_dup = client.post(
        "/api/auth/register",
        json={"username": "alice2", "email": "alice@gmail.com", "password": "password123"},
    )
    assert r_dup.status_code == 409

    # Logout & Login
    client.post("/api/auth/logout")
    r_login = client.post("/api/auth/login", json={"email": "alice@gmail.com", "password": "password123"})
    assert r_login.status_code == 200

    # /api/auth/me
    r_me = client.get("/api/auth/me")
    assert r_me.status_code == 200
    assert r_me.json()["email"] == "alice@gmail.com"

    # Save Gemini & Deepgram keys
    raw_gemini = "AIzaSyTestPlaintextGeminiKey9988"
    raw_deepgram = "dg_test_plaintext_secret_key_7766"
    r_put = client.put(
        "/api/integrations",
        json={"gemini_api_key": raw_gemini, "deepgram_api_key": raw_deepgram},
    )
    assert r_put.status_code == 200
    body = r_put.json()
    assert body["gemini_configured"] is True
    assert body["deepgram_configured"] is True
    assert body["cloud_ai_ready"] is True
    assert body["gemini_hint"] == "••••9988"
    assert body["deepgram_hint"] == "••••7766"
    assert raw_gemini not in r_put.text
    assert raw_deepgram not in r_put.text

    # Verify ciphertext in DB (plaintext must NOT appear)
    db = SessionMaker()
    try:
        integ = db.query(UserIntegration).first()
        assert integ is not None
        assert integ.gemini_key_encrypted.startswith("v1:")
        assert integ.deepgram_key_encrypted.startswith("v1:")
        assert raw_gemini not in integ.gemini_key_encrypted
        assert raw_deepgram not in integ.deepgram_key_encrypted
    finally:
        db.close()

    # Delete Gemini key -> cloud_ai_ready flips back to False
    r_del = client.delete("/api/integrations/gemini")
    assert r_del.status_code == 200
    assert r_del.json()["gemini_configured"] is False
    assert r_del.json()["cloud_ai_ready"] is False


def test_ssrf_guard_blocks_unsafe_urls(test_ctx):
    client, _ = test_ctx
    _reg_res = client.post(
        "/api/auth/register",
        json={"username": "bob", "email": "bob@gmail.com", "password": "password123"},
    )
    _verify_otp_from_register(client, _reg_res)

    for bad_url in [
        "http://example.com",
        "https://127.0.0.1",
        "https://169.254.169.254",
        "https://10.0.0.1",
    ]:
        r = client.put("/api/integrations", json={"indextts_url": bad_url})
        assert r.status_code == 400, f"Expected 400 for {bad_url}, got {r.status_code}"


def test_usage_isolation_per_user(test_ctx):
    client, SessionMaker = test_ctx

    u1 = client.post(
        "/api/auth/register",
        json={"username": "user1", "email": "u1@gmail.com", "password": "password123"},
    ).json()
    _verify_otp_from_register(client, u1)
    u2 = client.post(
        "/api/auth/register",
        json={"username": "user2", "email": "u2@gmail.com", "password": "password123"},
    ).json()
    _verify_otp_from_register(client, u2)

    db = SessionMaker()
    try:
        db.add(UsageLog(user_id=u1["id"], provider="gemini", operation="tts", chars_or_seconds=120.0, status="success"))
        db.add(UsageLog(user_id=u2["id"], provider="deepgram", operation="stt", chars_or_seconds=45.0, status="success"))
        db.commit()
    finally:
        db.close()

    # Currently logged in as u2
    r_u2 = client.get("/api/usage")
    assert r_u2.status_code == 200
    data_u2 = r_u2.json()
    assert len(data_u2["logs"]) == 1
    assert data_u2["logs"][0]["provider"] == "deepgram"
    assert len(data_u2["totals_by_provider"]) == 1
    assert data_u2["totals_by_provider"][0]["provider"] == "deepgram"
