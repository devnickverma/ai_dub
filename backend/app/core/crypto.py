"""AES-256-GCM encryption vault and secret masking utilities."""

import base64
import os
from typing import Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.core.config import settings

PREFIX = "v1:"


def _get_aesgcm() -> AESGCM:
    raw_b64 = os.environ.get("MASTER_ENCRYPTION_KEY") or settings.MASTER_ENCRYPTION_KEY
    if not raw_b64:
        raise RuntimeError("MASTER_ENCRYPTION_KEY is not configured.")
    try:
        key = base64.b64decode(raw_b64.strip())
    except Exception as exc:
        raise RuntimeError("MASTER_ENCRYPTION_KEY must be valid base64.") from exc
    if len(key) != 32:
        raise RuntimeError("MASTER_ENCRYPTION_KEY must decode to exactly 32 bytes (AES-256).")
    return AESGCM(key)


def encrypt_secret(plaintext: str) -> str:
    """Encrypt a secret using AES-256-GCM with a random 12-byte nonce."""
    aes = _get_aesgcm()
    nonce = os.urandom(12)
    ciphertext = aes.encrypt(nonce, plaintext.encode("utf-8"), None)
    return PREFIX + base64.b64encode(nonce + ciphertext).decode("ascii")


def decrypt_secret(token: str) -> str:
    """Decrypt a v1:<b64(nonce+ciphertext)> token in memory."""
    if not token.startswith(PREFIX):
        raise ValueError("Unsupported ciphertext format.")
    aes = _get_aesgcm()
    raw = base64.b64decode(token[len(PREFIX) :])
    if len(raw) < 13:
        raise ValueError("Malformed ciphertext payload.")
    nonce, ciphertext = raw[:12], raw[12:]
    return aes.decrypt(nonce, ciphertext, None).decode("utf-8")


def mask_secret(plaintext: Optional[str]) -> Optional[str]:
    if not plaintext:
        return None
    if len(plaintext) <= 4:
        return "••••"
    return f"••••{plaintext[-4:]}"


def mask_encrypted(encrypted: Optional[str]) -> Optional[str]:
    if not encrypted:
        return None
    try:
        return mask_secret(decrypt_secret(encrypted))
    except Exception:
        return "Configured (unreadable)"
