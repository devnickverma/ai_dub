"""Health check and safe diagnostics endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_verified_user
from app.models.entities import User, UserIntegration
from app.services import gemini_service, video_service

router = APIRouter(prefix="/api/health", tags=["health"])


@router.get("")
def health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    db_status = "connected"
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_status = "error"
    return {"status": "ok", "database": db_status}


@router.get("/diagnostics")
def health_diagnostics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_verified_user),
) -> dict[str, object]:
    """Return safe boolean diagnostics (never exposes key values or .env contents)."""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    integ = db.query(UserIntegration).filter(UserIntegration.user_id == current_user.id).first()
    return {
        "database": "connected" if db_ok else "error",
        "ffmpeg_available": video_service.is_ffmpeg_available(),
        "gemini_configured": bool(integ and integ.gemini_key_encrypted),
        "deepgram_configured": bool(integ and integ.deepgram_key_encrypted),
        "cooldowns": gemini_service.get_active_cooldowns_snapshot(),
    }
