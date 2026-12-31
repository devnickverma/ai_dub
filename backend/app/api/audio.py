"""Dedicated Audio Tools endpoints: Text-to-Audio (Deepgram Aura-2) & Audio-to-Text (Deepgram Nova-3)."""

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.crypto import decrypt_secret
from app.core.database import get_db
from app.core.security import get_current_user
from app.models.entities import UsageLog, User, UserIntegration
from app.services import deepgram_service

router = APIRouter(prefix="/api/audio", tags=["audio"])
MAX_AUDIO_UPLOAD_BYTES = 50 * 1024 * 1024


class TextToAudioRequest(BaseModel):
    model_config = {"str_strip_whitespace": True, "extra": "forbid"}

    text: str = Field(min_length=1, max_length=10000)
    voice_id: str = Field(default="aura-2-thalia-en", min_length=1, max_length=64)
    speed: float = Field(default=1.0, ge=0.7, le=1.5)
    expressivity: int = Field(default=0, ge=-2, le=2)
    engine: Literal["aura-2", "flux"] = "aura-2"
    format: Literal["mp3", "wav"] = "mp3"


def _get_deepgram_key(db: Session, user: User) -> str:
    integ = db.query(UserIntegration).filter(UserIntegration.user_id == user.id).first()
    if integ is None or not integ.deepgram_key_encrypted:
        raise HTTPException(status_code=400, detail="Add your Deepgram API key in Settings first.")
    key = decrypt_secret(integ.deepgram_key_encrypted)
    if not key:
        raise HTTPException(status_code=400, detail="Deepgram API key could not be decrypted.")
    return key


def _convert_wav_with_ffmpeg(wav_bytes: bytes, out_fmt: str, speed: float) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if out_fmt == "wav" and abs(speed - 1.0) < 1e-6:
            return wav_bytes
        raise HTTPException(status_code=500, detail="ffmpeg is required for MP3 conversion or speed adjustment.")

    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "in.wav"
        dst = Path(tmpdir) / f"out.{out_fmt}"
        src.write_bytes(wav_bytes)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
        if abs(speed - 1.0) >= 0.02:
            clamped = max(0.7, min(1.5, float(speed)))
            cmd += ["-filter:a", f"atempo={clamped:.2f}"]
        if out_fmt == "mp3":
            cmd += ["-c:a", "libmp3lame", "-b:a", "128k"]
        else:
            cmd += ["-c:a", "pcm_s16le"]
        cmd.append(str(dst))
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not dst.is_file():
            raise HTTPException(status_code=500, detail="Audio encoding failed.")
        return dst.read_bytes()


@router.post("/tts", response_model=None)
async def text_to_audio(
    req: TextToAudioRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    dg_key = _get_deepgram_key(db, current_user)
    use_flux = req.engine == "flux" or req.voice_id.strip().lower().startswith("flux-")
    if use_flux:
        raw_v = req.voice_id.strip().lower()
        resolved_voice = raw_v if raw_v.startswith("flux-") else "flux-sienna-en"
    else:
        resolved_voice = deepgram_service.resolve_tts_voice_id(req.voice_id)

    wav_bytes, dur_sec, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
        api_key=dg_key,
        script=req.text,
        voice_id=resolved_voice,
        speed=req.speed,
        expressivity=req.expressivity if use_flux else 0,
        page_number=1,
        allow_raw_flux=use_flux,
    )
    out_bytes = _convert_wav_with_ffmpeg(wav_bytes, req.format, req.speed)
    db.add(
        UsageLog(
            user_id=current_user.id,
            provider="deepgram",
            operation="audio_tools_tts",
            chars_or_seconds=float(len(req.text)),
            status="success",
        )
    )
    db.commit()
    media_type = "audio/mpeg" if req.format == "mp3" else "audio/wav"
    return Response(
        content=out_bytes,
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="speech.{req.format}"',
            "X-Audio-Duration": str(round(dur_sec, 2)),
        },
    )


@router.post("/stt")
async def audio_to_text(
    file: UploadFile = File(...),
    diarize: bool = Form(True),
    language: str = Form("multi"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, object]:
    dg_key = _get_deepgram_key(db, current_user)
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(raw_bytes) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 50 MB limit.")

    ctype = (file.content_type or "audio/mpeg").split(";")[0].strip() or "audio/mpeg"
    result = await deepgram_service.transcribe_nova3(
        api_key=dg_key,
        audio_bytes=raw_bytes,
        content_type=ctype,
        diarize=diarize,
        language=language,
    )
    db.add(
        UsageLog(
            user_id=current_user.id,
            provider="deepgram",
            operation="audio_tools_stt_nova3",
            chars_or_seconds=float(len(raw_bytes) / 1024.0),
            status="success",
        )
    )
    db.commit()
    return result
