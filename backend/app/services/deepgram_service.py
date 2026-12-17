"""Deepgram Flux TTS synthesis service (POST https://api.deepgram.com/v2/speak)."""

import re
from typing import Optional

import httpx
from fastapi import HTTPException

from app.services.gemini_service import ensure_wav_bytes

DEEPGRAM_FLUX_URL = "https://api.deepgram.com/v2/speak"

DEEPGRAM_FLUX_VOICES: list[dict[str, str]] = [
    {"id": "flux-haley-en", "name": "Haley", "trait": "Warm, conversational"},
    {"id": "flux-sienna-en", "name": "Sienna", "trait": "Expressive, clear"},
    {"id": "flux-jordan-en", "name": "Jordan", "trait": "Balanced narrator"},
    {"id": "flux-warren-en", "name": "Warren", "trait": "Deep, steady"},
    {"id": "flux-claire-en", "name": "Claire", "trait": "Crisp, articulate"},
    {"id": "flux-ross-en", "name": "Ross", "trait": "Friendly, natural"},
    {"id": "flux-marcus-en", "name": "Marcus", "trait": "Confident, authoritative"},
    {"id": "flux-naveen-en", "name": "Naveen", "trait": "Clear, engaging"},
    {"id": "flux-priya-en", "name": "Priya", "trait": "Bright, expressive"},
    {"id": "flux-deepak-en", "name": "Deepak", "trait": "Calm, measured"},
    {"id": "flux-meena-en", "name": "Meena", "trait": "Warm, storytelling"},
]


def strip_inline_cues(text: str) -> str:
    """Remove angle-bracket vocal/pause tags so Deepgram Flux does not read them literally."""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _clamp_speed(speed: float) -> float:
    clamped = max(0.5, min(1.5, float(speed)))
    return round(round(clamped / 0.05) * 0.05, 2)


async def synthesize_deepgram_flux(
    api_key: str,
    script: str,
    voice_id: str = "flux-haley-en",
    speed: float = 1.0,
    expressivity: Optional[int] = None,
) -> tuple[bytes, float]:
    """Synthesize spoken audio via Deepgram Flux v2/speak and return (wav_bytes, duration_sec)."""
    clean_text = strip_inline_cues(script)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Cannot synthesize empty narration script.")

    selected_voice = voice_id.strip() or "flux-haley-en"
    params: dict[str, str | float | int] = {
        "model": selected_voice,
        "speed": _clamp_speed(speed),
        "encoding": "linear16",
        "container": "wav",
        "sample_rate": 24000,
    }
    if expressivity is not None:
        params["expressivity"] = max(-2, min(2, int(expressivity)))

    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(DEEPGRAM_FLUX_URL, params=params, headers=headers, json={"text": clean_text})

        # Fallback retry if optional expressivity/container params are rejected by the endpoint
        if resp.status_code in (400, 422) and ("expressivity" in params or "container" in params):
            fallback_params: dict[str, str | float | int] = {
                "model": selected_voice,
                "speed": _clamp_speed(speed),
                "encoding": "linear16",
                "sample_rate": 24000,
            }
            resp = await client.post(
                DEEPGRAM_FLUX_URL,
                params=fallback_params,
                headers=headers,
                json={"text": clean_text},
            )

        if resp.status_code >= 400:
            detail = resp.text[:300] or f"HTTP {resp.status_code}"
            raise HTTPException(status_code=502, detail=f"Deepgram Flux TTS failed: {detail}")

        if not resp.content:
            raise HTTPException(status_code=502, detail="Deepgram Flux TTS returned empty audio.")

    return ensure_wav_bytes(resp.content)
