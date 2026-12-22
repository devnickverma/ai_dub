"""Client for optional user-supplied Google Colab IndexTTS-2.5 GPU Worker."""

from typing import Any, Optional

import httpx
from fastapi import HTTPException

from app.core.ssrf import validate_worker_url
from app.services.gemini_service import ensure_wav_bytes

SUPPORTED_INDEXTTS_LANGS = {"EN", "ZH", "JA", "ES", "AR"}


async def check_worker_health(worker_url: str, worker_token: str) -> dict[str, Any]:
    """Ping Colab worker /health with strict 5s timeout and SSRF validation."""
    safe_url = validate_worker_url(worker_url)
    token = (worker_token or "").strip()
    if not token:
        raise HTTPException(status_code=400, detail="Worker bearer token is required.")

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"{safe_url.rstrip('/')}/health",
                headers={"Authorization": f"Bearer {token}"},
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Colab worker timed out after 5s.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach Colab worker ({type(exc).__name__}). Is the Colab tunnel still running?",
        ) from exc

    if resp.status_code in (401, 403):
        raise HTTPException(status_code=resp.status_code, detail="Colab worker rejected the bearer token.")
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Colab worker health check returned HTTP {resp.status_code}: {resp.text[:200]}",
        )
    data = resp.json()
    return {
        "reachable": True,
        "status_code": 200,
        "engine": data.get("engine", "indextts-2.5"),
        "gpu": data.get("gpu", "unknown"),
        "vram_gb": data.get("vram_gb", 0.0),
        "ready": bool(data.get("ready", True)),
        "detail": f"Connected ({data.get('engine', 'indextts-2.5')} on {data.get('gpu', 'GPU')})",
    }


async def synthesize_indextts(
    worker_url: str,
    worker_token: str,
    text: str,
    lang: str = "EN",
    speaker_wav_bytes: Optional[bytes] = None,
    emo_alpha: float = 0.6,
    duration_factor: float = 1.0,
) -> tuple[bytes, float]:
    """Synthesize speech via user's Colab IndexTTS-2.5 worker and return (wav_bytes, duration_sec)."""
    safe_url = validate_worker_url(worker_url)
    token = (worker_token or "").strip()
    if not token:
        raise HTTPException(status_code=400, detail="Colab worker token is missing in Settings.")

    clean_text = (text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Cannot synthesize empty text with IndexTTS-2.5.")

    lang_code = (lang or "EN").strip().upper()
    if lang_code not in SUPPORTED_INDEXTTS_LANGS:
        raise HTTPException(
            status_code=400,
            detail=f"IndexTTS-2.5 supports EN, ZH, JA, ES, AR (got '{lang_code}').",
        )

    form_data = {
        "text": clean_text,
        "lang": lang_code,
        "emo_alpha": str(max(0.0, min(1.0, float(emo_alpha)))),
        "duration_factor": str(max(0.7, min(1.4, float(duration_factor)))),
    }
    files = None
    if speaker_wav_bytes:
        files = {"speaker_wav": ("ref.wav", speaker_wav_bytes, "audio/wav")}

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{safe_url.rstrip('/')}/synthesize",
                headers={"Authorization": f"Bearer {token}"},
                data=form_data,
                files=files,
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Colab IndexTTS-2.5 synthesis timed out after 90s.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail="Colab GPU worker disconnected or unreachable. Reconnect in Settings or switch to Cloud Deepgram.",
        ) from exc

    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Colab IndexTTS-2.5 returned HTTP {resp.status_code}: {resp.text[:250]}",
        )

    return ensure_wav_bytes(resp.content)
