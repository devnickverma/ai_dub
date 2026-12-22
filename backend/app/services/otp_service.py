"""6-digit numeric email OTP generation, hashing, rate-limiting, and verification."""

import hashlib
import hmac
import logging
import os
import re
import secrets
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Optional

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import _jwt_secret, is_verified_gmail, normalize_gmail
from app.models.entities import EmailOtp, User

logger = logging.getLogger(__name__)

OTP_TTL_SECONDS = 600
OTP_COOLDOWN_SECONDS = 60
OTP_MAX_ATTEMPTS = 5


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def generate_otp_code() -> str:
    """Generate a cryptographically random 6-digit numeric OTP."""
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_otp(email: str, code: str) -> str:
    """Compute keyed HMAC-SHA256 hash for an OTP code (never store plaintext OTP)."""
    key = _jwt_secret().encode("utf-8")
    msg = f"{normalize_gmail(email)}:{code.strip()}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def deliver_otp_email(email: str, code: str) -> str:
    """Send OTP via SMTP if configured; in local dev without SMTP, print dev OTP and return delivery mode."""
    smtp_host = os.environ.get("SMTP_HOST", "").strip()
    if not smtp_host:
        if not settings.COOKIE_SECURE:
            print(f"[DEV OTP] {email} -> {code} (valid {OTP_TTL_SECONDS // 60}m)", flush=True)
            return "dev_console"
        logger.info("OTP generated for %s (SMTP_HOST not configured)", email)
        return "disabled"

    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER", "").strip()
    smtp_pass = os.environ.get("SMTP_PASS", "").strip()
    smtp_from = os.environ.get("SMTP_FROM", smtp_user or "noreply@localhost").strip()

    msg = EmailMessage()
    msg["Subject"] = "Your AI Audio & Video Dubbing Studio verification code"
    msg["From"] = smtp_from
    msg["To"] = email
    msg.set_content(f"Your 6-digit verification code is: {code}\n\nThis code expires in {OTP_TTL_SECONDS // 60} minutes.")

    with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
        if os.environ.get("SMTP_STARTTLS", "true").lower() in ("1", "true", "yes"):
            server.starttls()
        if smtp_user and smtp_pass:
            server.login(smtp_user, smtp_pass)
        server.send_message(msg)
    return "smtp"


def request_email_otp(db: Session, user: User, email: Optional[str] = None) -> tuple[EmailOtp, str, Optional[str]]:
    """Issue a new 6-digit OTP for a verified @gmail.com account with cooldown rate limiting."""
    target_email = normalize_gmail(email or user.email)
    if not is_verified_gmail(target_email):
        raise HTTPException(status_code=400, detail="Only @gmail.com email addresses are allowed.")
    if target_email != normalize_gmail(user.email):
        raise HTTPException(status_code=403, detail="Email does not match your account.")

    now = _utcnow()
    latest = (
        db.query(EmailOtp)
        .filter(EmailOtp.user_id == user.id, EmailOtp.verified_at.is_(None))
        .order_by(EmailOtp.created_at.desc())
        .first()
    )
    if latest is not None:
        elapsed = (now - _ensure_utc(latest.created_at)).total_seconds()
        if elapsed < OTP_COOLDOWN_SECONDS:
            wait_sec = max(1, int(OTP_COOLDOWN_SECONDS - elapsed))
            raise HTTPException(status_code=429, detail=f"Please wait {wait_sec}s before requesting another OTP.")

    code = generate_otp_code()
    otp = EmailOtp(
        user_id=user.id,
        email=target_email,
        otp_hash=hash_otp(target_email, code),
        expires_at=now + timedelta(seconds=OTP_TTL_SECONDS),
        attempts=0,
        max_attempts=OTP_MAX_ATTEMPTS,
    )
    db.add(otp)
    db.commit()
    db.refresh(otp)

    delivery_mode = deliver_otp_email(target_email, code) or "dev_console"
    dev_otp = code if (delivery_mode == "dev_console" and not settings.COOKIE_SECURE) else None
    return otp, delivery_mode, dev_otp


def issue_otp_for_auth_flow(db: Session, user: User) -> tuple[str, Optional[str]]:
    """Issue an OTP during register/login without failing on cooldown if one is already active."""
    try:
        _otp, delivery_mode, dev_otp = request_email_otp(db, user, user.email)
        return delivery_mode, dev_otp
    except HTTPException as exc:
        if exc.status_code == 429:
            return ("cooldown", None)
        raise


def verify_email_otp(db: Session, user: User, code: str) -> User:
    """Verify a 6-digit OTP code, enforcing expiry and max-attempt lockout."""
    clean_code = (code or "").strip()
    if not re.fullmatch(r"\d{6}", clean_code):
        raise HTTPException(status_code=400, detail="OTP must be a 6-digit numeric code.")

    otp = (
        db.query(EmailOtp)
        .filter(EmailOtp.user_id == user.id, EmailOtp.verified_at.is_(None))
        .order_by(EmailOtp.created_at.desc())
        .first()
    )
    if otp is None:
        raise HTTPException(status_code=400, detail="No active OTP request found.")

    now = _utcnow()
    if now > _ensure_utc(otp.expires_at):
        raise HTTPException(status_code=400, detail="OTP has expired. Please request a new code.")

    if otp.attempts >= otp.max_attempts:
        raise HTTPException(status_code=429, detail="Too many invalid OTP attempts. Please request a new code.")

    expected_hash = hash_otp(otp.email, clean_code)
    if not hmac.compare_digest(otp.otp_hash, expected_hash):
        otp.attempts += 1
        db.commit()
        if otp.attempts >= otp.max_attempts:
            raise HTTPException(status_code=429, detail="Too many invalid OTP attempts. Please request a new code.")
        raise HTTPException(status_code=400, detail="Invalid OTP code.")

    otp.verified_at = now
    user.is_email_verified = True
    user.email_verified_at = now
    db.commit()
    db.refresh(user)
    return user
