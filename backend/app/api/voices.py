"""Voice catalog & cached audio preview endpoints for Deepgram Flux TTS (/v2/speak)."""

import hashlib
import re
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.crypto import decrypt_secret
from app.core.database import get_db
from app.core.security import get_current_user
from app.models.entities import User, UserIntegration
from app.services import deepgram_service

router = APIRouter(prefix="/api/voices", tags=["voices"])

DEEPGRAM_CATALOG: list[dict[str, str]] = [
    # Female (6)
    {
        "id": "aura-2-thalia-en",
        "name": "Thalia",
        "gender": "female",
        "tone": "American • Clear, Warm Narrator",
        "sample_text": "Welcome back. Let's walk through this story together, one clear scene at a time.",
    },
    {
        "id": "aura-2-luna-en",
        "name": "Luna",
        "gender": "female",
        "tone": "American • Soft, Natural",
        "sample_text": "Take a breath and listen closely to what happens next in the chapter.",
    },
    {
        "id": "aura-2-asteria-en",
        "name": "Asteria",
        "gender": "female",
        "tone": "American • Crisp, Expressive",
        "sample_text": "I made it in time! Let's see what happens next in the story.",
    },
    {
        "id": "aura-2-athena-en",
        "name": "Athena",
        "gender": "female",
        "tone": "British • Polished, Editorial",
        "sample_text": "Every detail matters when you want an audience to stay engaged from start to finish.",
    },
    {
        "id": "aura-2-hera-en",
        "name": "Hera",
        "gender": "female",
        "tone": "American • Smooth, Documentary",
        "sample_text": "Notice how every detail comes together when the pacing stays steady and clear.",
    },
    {
        "id": "aura-2-andromeda-en",
        "name": "Andromeda",
        "gender": "female",
        "tone": "American • Bright, Conversational",
        "sample_text": "I'm really glad you asked that—let's break it down step by step.",
    },
    # Male (6)
    {
        "id": "aura-2-apollo-en",
        "name": "Apollo",
        "gender": "male",
        "tone": "American • Natural, All-Rounder",
        "sample_text": "Let's walk through the key ideas clearly, keeping the pace natural and easy to follow.",
    },
    {
        "id": "aura-2-orion-en",
        "name": "Orion",
        "gender": "male",
        "tone": "American • Calm, Authoritative",
        "sample_text": "Let's review the core findings carefully before moving to the next section.",
    },
    {
        "id": "aura-2-arcas-en",
        "name": "Arcas",
        "gender": "male",
        "tone": "American • Warm, Conversational",
        "sample_text": "I made it in time thanks to you two. Leave the rest to me!",
    },
    {
        "id": "aura-2-aries-en",
        "name": "Aries",
        "gender": "male",
        "tone": "American • Warm, Energetic",
        "sample_text": "Let's trace each step of the architecture cleanly from input to output.",
    },
    {
        "id": "aura-2-zeus-en",
        "name": "Zeus",
        "gender": "male",
        "tone": "American • Deep, Dramatic",
        "sample_text": "Stand your ground and let the scene carry its full weight.",
    },
    {
        "id": "aura-2-odysseus-en",
        "name": "Odysseus",
        "gender": "male",
        "tone": "American • Calm, Storytelling",
        "sample_text": "And so the next chapter began, quieter than before, yet full of promise.",
    },
    # Expanded Verified Female (10)
    {"id": "aura-2-helena-en", "name": "Helena", "gender": "female", "tone": "American • Caring, Friendly", "sample_text": "I'm here to guide you through each step at a comfortable pace."},
    {"id": "aura-2-aurora-en", "name": "Aurora", "gender": "female", "tone": "American • Expressive, Luminous", "sample_text": "Look closely at how the light shifts across the horizon."},
    {"id": "aura-2-iris-en", "name": "Iris", "gender": "female", "tone": "American • Warm, Articulate", "sample_text": "Every paragraph brings a clearer picture of the whole story."},
    {"id": "aura-2-juno-en", "name": "Juno", "gender": "female", "tone": "American • Confident, Modern", "sample_text": "Let's dive straight into the key takeaways from this report."},
    {"id": "aura-2-minerva-en", "name": "Minerva", "gender": "female", "tone": "American • Thoughtful, Scholarly", "sample_text": "Notice the underlying pattern connecting these two experiments."},
    {"id": "aura-2-phoebe-en", "name": "Phoebe", "gender": "female", "tone": "American • Energetic, Upbeat", "sample_text": "Great news! Everything synced cleanly on the very first run."},
    {"id": "aura-2-vesta-en", "name": "Vesta", "gender": "female", "tone": "American • Gentle, Reassuring", "sample_text": "Take a quiet moment before we turn to the next chapter."},
    {"id": "aura-2-cora-en", "name": "Cora", "gender": "female", "tone": "American • Clear, Direct", "sample_text": "Here is the exact summary you need before moving forward."},
    {"id": "aura-2-ophelia-en", "name": "Ophelia", "gender": "female", "tone": "American • Poetic, Expressive", "sample_text": "The wind carried a faint echo across the silent valley."},
    {"id": "aura-2-pandora-en", "name": "Pandora", "gender": "female", "tone": "British • Crisp, Engaging", "sample_text": "Let's uncover what lies behind this intriguing discovery."},
    # Expanded Verified Male (10)
    {"id": "aura-2-draco-en", "name": "Draco", "gender": "male", "tone": "British • Bold, Theatrical", "sample_text": "Stand ready, for the final trial begins right now."},
    {"id": "aura-2-hermes-en", "name": "Hermes", "gender": "male", "tone": "American • Brisk, Informative", "sample_text": "Next up, let's walk through the three core metrics."},
    {"id": "aura-2-hyperion-en", "name": "Hyperion", "gender": "male", "tone": "Australian • Warm, Steady", "sample_text": "Welcome aboard. Let's explore the landscape together."},
    {"id": "aura-2-jupiter-en", "name": "Jupiter", "gender": "male", "tone": "American • Rich, Resonant", "sample_text": "This landmark moment reshaped the entire discipline."},
    {"id": "aura-2-mars-en", "name": "Mars", "gender": "male", "tone": "American • Firm, Commanding", "sample_text": "Focus on the objective and execute each stage cleanly."},
    {"id": "aura-2-neptune-en", "name": "Neptune", "gender": "male", "tone": "American • Smooth, Measured", "sample_text": "Beneath the surface, the currents move with quiet precision."},
    {"id": "aura-2-orpheus-en", "name": "Orpheus", "gender": "male", "tone": "American • Confident, Trustworthy", "sample_text": "Let's review the findings together, step by step."},
    {"id": "aura-2-saturn-en", "name": "Saturn", "gender": "male", "tone": "American • Deep, Grounded", "sample_text": "Over time, small refinements build lasting reliability."},
    {"id": "aura-2-atlas-en", "name": "Atlas", "gender": "male", "tone": "American • Strong, Narrator", "sample_text": "From the opening page, the stakes could not be higher."},
    {"id": "aura-2-pluto-en", "name": "Pluto", "gender": "male", "tone": "American • Low, Dramatic", "sample_text": "In the shadows of the archive, a single clue remained."},
]

FLUX_EXPRESSIVE_CATALOG: list[dict[str, str]] = [
    {"id": "flux-sienna-en", "name": "Sienna", "gender": "female", "tone": "American • Warm Storyteller (Default)", "sample_text": "Welcome back. Let's walk through this story together."},
    {"id": "flux-heather-en", "name": "Heather", "gender": "female", "tone": "American • Smooth Documentary", "sample_text": "Every detail comes together when pacing stays steady."},
    {"id": "flux-florence-en", "name": "Florence", "gender": "female", "tone": "British • Polished Editorial", "sample_text": "Notice how each scene builds on the previous idea."},
    {"id": "flux-hannah-en", "name": "Hannah", "gender": "female", "tone": "American • Crisp, Clear", "sample_text": "Let's review the highlights cleanly."},
    {"id": "flux-jess-en", "name": "Jess", "gender": "female", "tone": "American • Bright, Conversational", "sample_text": "I'm really glad you asked that!"},
    {"id": "flux-priya-en", "name": "Priya", "gender": "female", "tone": "Indian • Warm, Expressive", "sample_text": "Let's break this concept down step by step."},
    {"id": "flux-cliff-en", "name": "Cliff", "gender": "male", "tone": "American • Deep, Confident", "sample_text": "Listen closely to what happens next."},
    {"id": "flux-jordan-en", "name": "Jordan", "gender": "male", "tone": "American • Natural All-Rounder", "sample_text": "Let's walk through the key ideas clearly."},
    {"id": "flux-cole-en", "name": "Cole", "gender": "male", "tone": "American • Clear, Technical", "sample_text": "Let's trace each step from input to output."},
    {"id": "flux-rohan-en", "name": "Rohan", "gender": "male", "tone": "Indian • Calm, Articulate", "sample_text": "Here is how the pipeline processes each stage."},
    {"id": "flux-wade-en", "name": "Wade", "gender": "male", "tone": "American • Warm, Conversational", "sample_text": "Leave the rest to me!"},
    {"id": "flux-warren-en", "name": "Warren", "gender": "male", "tone": "American • Deep, Dramatic", "sample_text": "Stand your ground and let the scene carry its weight."},
]


class VoicePreviewRequest(BaseModel):
    model_config = {"str_strip_whitespace": True, "extra": "forbid"}

    voice_id: str = Field(min_length=1, max_length=64)
    speed: float = Field(default=1.0, ge=0.7, le=1.5)
    expressivity: int = Field(default=0, ge=-2, le=2)
    text: Optional[str] = Field(default=None, max_length=400)


def _public_voice_samples_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "frontend" / "public" / "voice-samples"


def _storage_voice_samples_dir() -> Path:
    return Path(settings.STORAGE_DIR).resolve() / "voice_samples"


def _find_cached_default_sample(voice_id: str) -> Optional[Path]:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", voice_id)
    for base in (_public_voice_samples_dir(), _storage_voice_samples_dir()):
        candidate = base / f"{safe_id}.mp3"
        if candidate.is_file() and candidate.stat().st_size > 128:
            return candidate
    return None


@router.get("/catalog")
def get_voices_catalog(_current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "engines": [
            {
                "id": "cloud_deepgram",
                "name": "Deepgram Aura-2",
                "tagline": "Fast, crystal-clear neural TTS (/v1/speak) across 32 verified English voices.",
                "voices": DEEPGRAM_CATALOG,
            },
            {
                "id": "deepgram_flux",
                "name": "Deepgram Flux Expressive",
                "tagline": "Expressive neural TTS (/v2/speak) with 5 real expressivity levels (-2 to +2).",
                "voices": FLUX_EXPRESSIVE_CATALOG,
            },
        ]
    }


@router.get("/sample/{voice_id}", response_model=None)
def get_voice_sample(voice_id: str) -> Response:
    resolved_id = deepgram_service.resolve_flux_voice_id(voice_id)
    entry = next((v for v in DEEPGRAM_CATALOG if v["id"] == resolved_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail="Voice not found in catalog.")

    cached_path = _find_cached_default_sample(resolved_id)
    if cached_path is None:
        raise HTTPException(status_code=404, detail="Sample audio not cached yet.")
    return FileResponse(path=str(cached_path), media_type="audio/mpeg")


@router.post("/preview", response_model=None)
async def preview_voice(
    req: VoicePreviewRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    resolved_id = deepgram_service.resolve_flux_voice_id(req.voice_id)
    entry = next((v for v in DEEPGRAM_CATALOG if v["id"] == resolved_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail="Voice not found in catalog.")

    is_default_clip = abs(req.speed - 1.0) < 1e-6 and req.expressivity == 0 and not req.text
    if is_default_clip:
        cached_default = _find_cached_default_sample(resolved_id)
        if cached_default is not None:
            return FileResponse(path=str(cached_default), media_type="audio/mpeg")

    samples_root = _storage_voice_samples_dir()
    if is_default_clip:
        samples_root.mkdir(parents=True, exist_ok=True)
        cache_path = samples_root / f"{resolved_id}.mp3"
    else:
        cache_dir = samples_root / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(
            f"{resolved_id}|{req.speed:.2f}|{req.expressivity}|{req.text or ''}".encode("utf-8")
        ).hexdigest()[:20]
        cache_path = cache_dir / f"{resolved_id}_{digest}.mp3"

    if cache_path.is_file() and cache_path.stat().st_size > 128:
        return FileResponse(path=str(cache_path), media_type="audio/mpeg")

    integ = db.query(UserIntegration).filter(UserIntegration.user_id == current_user.id).first()
    if integ is None or not integ.deepgram_key_encrypted:
        raise HTTPException(status_code=400, detail="Add your Deepgram API key in Settings to audition voices live.")
    dg_key = decrypt_secret(integ.deepgram_key_encrypted)
    if not dg_key:
        raise HTTPException(status_code=400, detail="Deepgram API key could not be decrypted.")

    script = (req.text or entry["sample_text"]).strip()
    mp3_bytes = await deepgram_service.synthesize_deepgram_flux_mp3(
        api_key=dg_key,
        script=script,
        voice_id=resolved_id,
        speed=req.speed,
        expressivity=req.expressivity,
    )
    cache_path.write_bytes(mp3_bytes)
    return Response(content=mp3_bytes, media_type="audio/mpeg")


@router.get("/demo/{engine}/{voice_id:path}", response_model=None)
async def get_voice_demo(
    engine: str,
    voice_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Response:
    clean_eng = engine.strip().lower()
    if clean_eng not in ("deepgram", "cloud_deepgram"):
        raise HTTPException(status_code=400, detail="Unsupported voice engine. Only Deepgram Flux demos are available.")

    resolved_id = deepgram_service.resolve_flux_voice_id(voice_id)
    entry = next((v for v in DEEPGRAM_CATALOG if v["id"] == resolved_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail="Voice not found in catalog.")

    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"dg_{resolved_id}")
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
        voice_id=resolved_id,
        speed=1.0,
        expressivity=0,
        page_number=1,
    )
    wav_path.write_bytes(wav_bytes)
    return Response(content=wav_bytes, media_type="audio/wav")
