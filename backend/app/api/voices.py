"""Voice catalog & cached audio demo preview endpoints for Pocket TTS and Deepgram."""

import re
import wave
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.crypto import decrypt_secret
from app.core.database import get_db
from app.core.security import get_current_user
from app.models.entities import User, UserIntegration
from app.services import deepgram_service

router = APIRouter(prefix="/api/voices", tags=["voices"])

DEEPGRAM_CATALOG: list[dict[str, str]] = [
    {
        "id": "flux-cliff-en",
        "name": "Cliff",
        "gender": "male",
        "tone": "Deep & Confident Narrator",
        "sample_text": "Welcome back. Let's walk through this story together, one clear scene at a time.",
    },
    {
        "id": "flux-wade-en",
        "name": "Wade",
        "gender": "male",
        "tone": "Warm & Conversational Hero",
        "sample_text": "I made it in time thanks to you two. Leave the rest to me!",
    },
    {
        "id": "flux-kelsey-en",
        "name": "Kelsey",
        "gender": "female",
        "tone": "Bright & Expressive",
        "sample_text": "I did it! I feel like I've finally found my true voice.",
    },
    {
        "id": "flux-sean-en",
        "name": "Sean",
        "gender": "male",
        "tone": "Calm British Storyteller",
        "sample_text": "Notice how every detail comes alive when the pacing slows down.",
    },
    {
        "id": "flux-luna-en",
        "name": "Luna",
        "gender": "female",
        "tone": "Soft & Natural",
        "sample_text": "Take a breath and listen closely to what happens next.",
    },
]

POCKET_DEFAULT_CATALOG: list[dict[str, str]] = [
    {
        "id": "catalog/jean",
        "name": "Jean",
        "gender": "male",
        "tone": "Deep Dramatic Narrator",
        "sample_text": "And those who inherited their blood now stand at the edge of destiny.",
    },
    {
        "id": "catalog/stuart_bell",
        "name": "Stuart",
        "gender": "male",
        "tone": "Commanding Antagonist",
        "sample_text": "Impossible! That kind of power shouldn't belong to someone like you.",
    },
    {
        "id": "catalog/marius",
        "name": "Marius",
        "gender": "male",
        "tone": "Energetic Young Hero",
        "sample_text": "We can't win with half measures. Stay sharp and follow my lead!",
    },
    {
        "id": "catalog/azelma",
        "name": "Azelma",
        "gender": "female",
        "tone": "Bright Youthful Spirit",
        "sample_text": "Right! I'm ready whenever you are—let's do this together!",
    },
    {
        "id": "catalog/estelle",
        "name": "Estelle",
        "gender": "female",
        "tone": "Clear & Warm",
        "sample_text": "Every chapter has a turning point, and this is ours.",
    },
    {
        "id": "catalog/alba",
        "name": "Alba",
        "gender": "female",
        "tone": "Calm Conversational",
        "sample_text": "Let's take a steady pace and keep every detail crystal clear.",
    },
]


@router.get("/catalog")
def get_voices_catalog(_current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "engines": [
            {
                "id": "cloud_deepgram",
                "name": "Deepgram",
                "tagline": "Cloud neural voices (Aura-2 / Flux) with natural prosody and fast turn-around.",
                "voices": DEEPGRAM_CATALOG,
            },
        ]
    }


@router.get("/demo/{engine}/{voice_id:path}", response_model=None)
async def get_voice_demo(
    engine: str,
    voice_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    clean_eng = engine.strip().lower()
    if clean_eng not in ("deepgram", "cloud_deepgram"):
        raise HTTPException(status_code=400, detail="Unsupported voice engine. Only Deepgram voice demos are available.")

    entry = next((v for v in DEEPGRAM_CATALOG if v["id"] == voice_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail="Voice not found in catalog.")

    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"dg_{voice_id}")
    cache_dir = settings.effective_models_dir / "voice_demos"
    cache_dir.mkdir(parents=True, exist_ok=True)
    wav_path = cache_dir / f"{safe_name}.wav"

    if wav_path.is_file() and wav_path.stat().st_size > 512:
        return FileResponse(path=str(wav_path), media_type="audio/wav")

    integ = db.query(UserIntegration).filter(UserIntegration.user_id == current_user.id).first()
    if integ is None or not integ.deepgram_key_encrypted:
        raise HTTPException(status_code=400, detail="Add your Speech & Voice API key in Settings to preview Deepgram voices.")
    dg_key = decrypt_secret(integ.deepgram_key_encrypted)
    if not dg_key:
        raise HTTPException(status_code=400, detail="Speech & Voice API key could not be decrypted.")

    wav_bytes, _, _ = await deepgram_service.synthesize_deepgram_flux_detailed(
        api_key=dg_key,
        script=entry["sample_text"],
        voice_id=voice_id,
        speed=1.0,
        expressivity=0,
        page_number=1,
    )
    wav_path.write_bytes(wav_bytes)
    return Response(content=wav_bytes, media_type="audio/wav")
