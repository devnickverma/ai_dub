"""Tests for direct @gmail.com email/password auth and project sharing."""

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
os.environ["JWT_SECRET"] = "test-jwt-secret-gmail-direct"
os.environ["SKIP_STARTUP_SCHEMA_SYNC"] = "1"

from app.core.database import get_db  # noqa: E402
from app.core.security import is_verified_gmail  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Base, Project  # noqa: E402


@pytest.fixture()
def test_ctx(tmp_path: Path):
    db_file = tmp_path / "test_gmail_direct.db"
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


def test_direct_register_login_protected_routes_and_share(test_ctx):
    client, SessionMaker = test_ctx

    # 1. Direct register grants immediate full session
    r_reg = client.post(
        "/api/auth/register",
        json={"username": "sharer", "email": "Sharer@Gmail.com", "password": "password123"},
    )
    assert r_reg.status_code == 200
    user_id = r_reg.json()["id"]
    assert r_reg.json()["email"] == "sharer@gmail.com"

    for path in ["/api/integrations", "/api/pdf/projects", "/api/video/projects", "/api/usage"]:
        assert client.get(path).status_code == 200

    # 2. Logout & direct login grants immediate full session
    client.post("/api/auth/logout")
    assert client.get("/api/integrations").status_code == 401
    r_login = client.post("/api/auth/login", json={"email": "sharer@gmail.com", "password": "password123"})
    assert r_login.status_code == 200
    assert client.get("/api/integrations").status_code == 200

    # 3. Project sharing enforces @gmail.com recipient without OTP gate
    with SessionMaker() as db:
        proj = Project(user_id=user_id, type="video_dub", title="Demo Dub")
        db.add(proj)
        db.commit()
        db.refresh(proj)
        project_id = str(proj.id)

    r_nongmail = client.post(
        f"/api/projects/{project_id}/share",
        json={"recipient_email": "friend@company.com", "permission": "viewer"},
    )
    assert r_nongmail.status_code == 400
    assert "@gmail.com" in r_nongmail.json()["detail"]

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
