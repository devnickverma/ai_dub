"""Tests for strict @gmail.com validation, 6-digit OTP verification, and share-gate enforcement."""

import base64
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ["MASTER_ENCRYPTION_KEY"] = base64.b64encode(os.urandom(32)).decode("ascii")
os.environ["JWT_SECRET"] = "test-jwt-secret-gmail-otp"

from app.core.database import get_db  # noqa: E402
from app.core.security import is_verified_gmail  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Base, EmailOtp, Project, User  # noqa: E402
from app.services import otp_service  # noqa: E402


@pytest.fixture()
def test_ctx(tmp_path: Path):
    db_file = tmp_path / "test_gmail_otp.db"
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


def test_is_verified_gmail_helper():
    assert is_verified_gmail("  Alice.Smith+dub@Gmail.Com ") is True
    assert is_verified_gmail("bob123@gmail.com") is True
    assert is_verified_gmail("alice@yahoo.com") is False
    assert is_verified_gmail("alice@googlemail.com") is False
    assert is_verified_gmail("alice@gmail.com.evil.com") is False
    assert is_verified_gmail("alice..bob@gmail.com") is False
    assert is_verified_gmail("@gmail.com") is False
    assert is_verified_gmail("") is False


def test_non_gmail_rejected_on_register_and_login(test_ctx):
    client, _ = test_ctx

    r_reg = client.post(
        "/api/auth/register",
        json={"username": "nongmail", "email": "user@yahoo.com", "password": "password123"},
    )
    assert r_reg.status_code == 400
    assert "@gmail.com" in r_reg.json()["detail"]

    r_login = client.post(
        "/api/auth/login",
        json={"email": "user@outlook.com", "password": "password123"},
    )
    assert r_login.status_code == 400
    assert "@gmail.com" in r_login.json()["detail"]


def test_otp_lifecycle_cooldown_expiry_lockout_and_verify(test_ctx, monkeypatch):
    client, SessionMaker = test_ctx
    sent_codes: list[tuple[str, str]] = []
    monkeypatch.setattr(otp_service, "deliver_otp_email", lambda email, code: sent_codes.append((email, code)))

    r_reg = client.post(
        "/api/auth/register",
        json={"username": "otpuser", "email": "OtpUser@Gmail.com", "password": "password123"},
    )
    assert r_reg.status_code == 200
    assert r_reg.json()["email"] == "otpuser@gmail.com"
    assert r_reg.json()["is_email_verified"] is False

    # Request OTP -> stored hashed, never plaintext
    r_req = client.post("/api/auth/request-otp", json={})
    assert r_req.status_code == 200
    assert r_req.json()["sent"] is True
    assert len(sent_codes) == 1
    captured_code = sent_codes[0][1]
    assert captured_code.isdigit() and len(captured_code) == 6

    with SessionMaker() as db:
        otp_row = db.query(EmailOtp).first()
        assert otp_row is not None
        assert otp_row.otp_hash != captured_code
        assert otp_row.verified_at is None

    # Immediate second request hits cooldown -> 429
    r_cool = client.post("/api/auth/request-otp", json={})
    assert r_cool.status_code == 429

    # Expired OTP -> 400
    with SessionMaker() as db:
        otp_row = db.query(EmailOtp).first()
        otp_row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    r_exp = client.post("/api/auth/verify-otp", json={"code": captured_code})
    assert r_exp.status_code == 400
    assert "expired" in r_exp.json()["detail"].lower()

    # Reset expiry + test 5 wrong attempts -> lockout 429
    with SessionMaker() as db:
        otp_row = db.query(EmailOtp).first()
        otp_row.expires_at = datetime.now(timezone.utc) + timedelta(minutes=10)
        db.commit()

    wrong_code = "000000" if captured_code != "000000" else "999999"
    for i in range(4):
        r_bad = client.post("/api/auth/verify-otp", json={"code": wrong_code})
        assert r_bad.status_code == 400, f"attempt {i+1} got {r_bad.status_code}"
    r_lock = client.post("/api/auth/verify-otp", json={"code": wrong_code})
    assert r_lock.status_code == 429
    assert "Too many" in r_lock.json()["detail"]

    # Even valid code is blocked once locked out
    r_blocked = client.post("/api/auth/verify-otp", json={"code": captured_code})
    assert r_blocked.status_code == 429

    # Allow fresh OTP by backdating created_at past cooldown, then verify validly
    with SessionMaker() as db:
        otp_row = db.query(EmailOtp).order_by(EmailOtp.created_at.desc()).first()
        otp_row.created_at = datetime.now(timezone.utc) - timedelta(seconds=120)
        db.commit()

    r_req2 = client.post("/api/auth/request-otp", json={})
    assert r_req2.status_code == 200
    fresh_code = sent_codes[-1][1]

    r_ok = client.post("/api/auth/verify-otp", json={"code": fresh_code})
    assert r_ok.status_code == 200
    assert r_ok.json()["is_email_verified"] is True
    assert r_ok.json()["email_verified_at"] is not None


def test_share_gate_requires_verified_actor_and_gmail_recipient(test_ctx, monkeypatch):
    client, SessionMaker = test_ctx
    sent_codes: list[tuple[str, str]] = []
    monkeypatch.setattr(otp_service, "deliver_otp_email", lambda email, code: sent_codes.append((email, code)))

    r_reg = client.post(
        "/api/auth/register",
        json={"username": "sharer", "email": "sharer@gmail.com", "password": "password123"},
    )
    assert r_reg.status_code == 200
    user_id = r_reg.json()["id"]

    with SessionMaker() as db:
        proj = Project(user_id=user_id, type="video_dub", title="Demo Dub")
        db.add(proj)
        db.commit()
        db.refresh(proj)
        project_id = str(proj.id)

    # Unverified actor cannot share -> 403
    r_unverified = client.post(
        f"/api/projects/{project_id}/share",
        json={"recipient_email": "friend@gmail.com", "permission": "viewer"},
    )
    assert r_unverified.status_code == 403
    assert "OTP" in r_unverified.json()["detail"]

    # Verify actor via OTP
    assert client.post("/api/auth/request-otp", json={}).status_code == 200
    assert client.post("/api/auth/verify-otp", json={"code": sent_codes[-1][1]}).status_code == 200

    # Non-Gmail recipient rejected -> 400
    r_nongmail = client.post(
        f"/api/projects/{project_id}/share",
        json={"recipient_email": "friend@company.com", "permission": "viewer"},
    )
    assert r_nongmail.status_code == 400
    assert "@gmail.com" in r_nongmail.json()["detail"]

    # Valid Gmail recipient succeeds -> 200
    r_ok = client.post(
        f"/api/projects/{project_id}/share",
        json={"recipient_email": "Friend.One@Gmail.com", "permission": "editor"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["recipient_email"] == "friend.one@gmail.com"
    assert r_ok.json()["permission"] == "editor"

    r_list = client.get(f"/api/projects/{project_id}/shares")
    assert r_list.status_code == 200
    assert len(r_list.json()) == 1
