"""bcrypt password hashing and HTTP-only JWT session authentication."""

import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.entities import User

COOKIE_NAME = "saas_session"
JWT_ALGORITHM = "HS256"
TOKEN_EXPIRE_HOURS = 24 * 7
_GMAIL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.+_-]{0,62}[a-z0-9])?@gmail\.com$")


def normalize_gmail(email: str) -> str:
    """Trim and lowercase an email address."""
    return (email or "").strip().lower()


def is_verified_gmail(email: str) -> bool:
    """Return True only when the normalized email has an exact @gmail.com domain."""
    norm = normalize_gmail(email)
    if not norm or "@" not in norm:
        return False
    local = norm.split("@", 1)[0]
    if ".." in local:
        return False
    return bool(_GMAIL_RE.match(norm))


def _jwt_secret() -> str:
    return os.environ.get("JWT_SECRET_KEY") or os.environ.get("JWT_SECRET") or settings.effective_jwt_secret


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8")[:72], bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8")[:72], password_hash.encode("utf-8"))
    except Exception:
        return False


def create_access_token(user: User, scope: str = "full") -> str:
    now = datetime.now(timezone.utc)
    ttl = timedelta(minutes=15) if scope == "otp_pending" else timedelta(hours=TOKEN_EXPIRE_HOURS)
    payload = {
        "sub": str(user.id),
        "username": user.username,
        "role": user.role,
        "scope": scope,
        "iat": int(now.timestamp()),
        "exp": int((now + ttl).timestamp()),
    }
    return jwt.encode(payload, _jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    return jwt.decode(token, _jwt_secret(), algorithms=[JWT_ALGORITHM])


def set_session_cookie(response: Response, token: str, max_age: Optional[int] = None) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.COOKIE_SECURE,
        max_age=max_age if max_age is not None else TOKEN_EXPIRE_HOURS * 3600,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=COOKIE_NAME, path="/")


def get_current_user_optional(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    try:
        payload = decode_access_token(token)
        user_id = str(payload.get("sub", ""))
    except Exception:
        return None
    if not user_id:
        return None
    return db.query(User).filter(User.id == user_id).first()


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    user = get_current_user_optional(request, db)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def get_verified_user(request: Request, db: Session = Depends(get_db)) -> User:
    """Require an authenticated full session AND completed Gmail OTP verification."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required.")
    try:
        payload = decode_access_token(token)
        user_id = str(payload.get("sub", ""))
        scope = str(payload.get("scope", "full"))
    except Exception:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if not user_id:
        raise HTTPException(status_code=401, detail="Authentication required.")
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if scope != "full" or not user.is_email_verified:
        raise HTTPException(status_code=403, detail="EMAIL_OTP_REQUIRED")
    return user
