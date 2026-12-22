"""Tests for strict @gmail.com validation, serialized OTP auth flow, schema sync, and share-gate enforcement."""

import base64
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ["MASTER_ENCRYPTION_KEY"] = base64.b64encode(os.urandom(32)).decode("ascii")
os.environ["JWT_SECRET"] = "test-jwt-secret-gmail-otp"
os.environ["SKIP_STARTUP_SCHEMA_SYNC"] = "1"

from app.core.database import ensure_schema_columns, get_db  # noqa: E402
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


def test_ensure_schema_columns_adds_missing_columns(tmp_path: Path):
    db_file = tmp_path / "legacy_schema.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE users (id TEXT PRIMARY KEY, username TEXT NOT NULL, email TEXT NOT NULL, "
                "password_hash TEXT NOT NULL, role TEXT NOT NULL, created_at DATETIME NOT NULL)"
            )
        )
    added_1 = ensure_schema_columns(eng)
    assert "users.is_email_verified" in added_1
    assert "users.email_verified_at" in added_1
    added_2 = ensure_schema_columns(eng)
    assert added_2 == []
    eng.dispose()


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


def test_serialized_otp_gate_register_login_and_protected_routes(test_ctx, monkeypatch):
    client, _ = test_ctx
    sent_codes: list[tuple[str, str]] = []
    monkeypatch.setattr(otp_service, "deliver_otp_email", lambda email, code: (sent_codes.append((email, code)), "dev_console")[1])

    # 1. Register issues OTP automatically and restricts session to otp_pending
    r_reg = client.post(
        "/api/auth/register",
        json={"username": "serial_user", "email": "SerialUser@Gmail.com", "password": "password123"},
    )
    assert r_reg.status_code == 200
    body = r_reg.json()
    assert body["is_email_verified"] is False
    assert body["requires_verification"] is True
    assert len(sent_codes) == 1
    first_code = sent_codes[0][1]

    # /api/auth/me shows unverified pending state
    r_me = client.get("/api/auth/me")
    assert r_me.status_code == 200
    assert r_me.json()["is_email_verified"] is False
    assert r_me.json()["requires_verification"] is True

    # Protected routes reject unverified session with 403 EMAIL_OTP_REQUIRED
    for path in ["/api/integrations", "/api/pdf/projects", "/api/video/projects", "/api/usage"]:
        r_prot = client.get(path)
        assert r_prot.status_code == 403, f"{path} returned {r_prot.status_code}"
        assert r_prot.json()["detail"] == "EMAIL_OTP_REQUIRED"

    # Non-Gmail rejected on request-otp too
    r_bad_otp = client.post("/api/auth/request-otp", json={"email": "other@yahoo.com"})
    assert r_bad_otp.status_code == 400

    # 2. Logout and login while still unverified -> blocked from full access, routed to OTP
    client.post("/api/auth/logout")
    r_login = client.post("/api/auth/login", json={"email": "serialuser@gmail.com", "password": "password123"})
    assert r_login.status_code == 200
    assert r_login.json()["is_email_verified"] is False
    assert r_login.json()["requires_verification"] is True
    assert client.get("/api/integrations").status_code == 403

    # 3. Verify OTP -> upgrades cookie to full session and unlocks all protected routes
    r_ver = client.post("/api/auth/verify-otp", json={"code": first_code})
    assert r_ver.status_code == 200
    assert r_ver.json()["is_email_verified"] is True
    assert r_ver.json()["requires_verification"] is False

    for path in ["/api/integrations", "/api/pdf/projects", "/api/video/projects", "/api/usage"]:
        r_ok = client.get(path)
        assert r_ok.status_code == 200, f"{path} returned {r_ok.status_code}"


def test_otp_lifecycle_cooldown_expiry_lockout_and_verify(test_ctx, monkeypatch):
    client, SessionMaker = test_ctx
    sent_codes: list[tuple[str, str]] = []
    monkeypatch.setattr(otp_service, "deliver_otp_email", lambda email, code: (sent_codes.append((email, code)), "dev_console")[1])

    r_reg = client.post(
        "/api/auth/register",
        json={"username": "otpuser", "email": "OtpUser@Gmail.com", "password": "password123"},
    )
    assert r_reg.status_code == 200
    assert r_reg.json()["email"] == "otpuser@gmail.com"
    assert r_reg.json()["is_email_verified"] is False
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
    monkeypatch.setattr(otp_service, "deliver_otp_email", lambda email, code: (sent_codes.append((email, code)), "dev_console")[1])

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

    # Verify actor via OTP issued on registration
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
