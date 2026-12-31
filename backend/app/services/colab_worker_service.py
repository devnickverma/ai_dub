"""Client for optional user-supplied Google Colab IndexTTS-2.5 GPU Worker."""

import asyncio
import shutil
import subprocess
from typing import Any, Optional

import httpx
from fastapi import HTTPException

from app.core.ssrf import validate_worker_url
from app.services.gemini_service import ensure_wav_bytes

SUPPORTED_INDEXTTS_LANGS = {"EN", "ZH", "JA", "ES", "AR"}


def _normalize_ref_wav_24k_mono(wav_bytes: bytes) -> bytes:
    """Normalize speaker reference WAV to clean 24 kHz mono PCM WAV before uploading to Colab."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not wav_bytes:
        return wav_bytes
    try:
        res = subprocess.run(
            [ffmpeg, "-y", "-i", "pipe:0", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"],
            input=wav_bytes,
            capture_output=True,
            timeout=15,
        )
        if res.returncode == 0 and len(res.stdout) > 1000:
            return res.stdout
    except Exception:
        pass
    return wav_bytes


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
                headers={"Authorization": f"Bearer {token}", "User-Agent": "ai-dub-backend/1.0"},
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


async def upload_reference_wav(
    worker_url: str,
    worker_token: str,
    speaker_wav_bytes: bytes,
) -> Optional[str]:
    """Upload a speaker reference WAV once to Colab /refs/upload and return its ref_hash if supported."""
    if not speaker_wav_bytes:
        return None
    safe_url = validate_worker_url(worker_url)
    token = (worker_token or "").strip()
    if not token:
        return None
    norm_ref = await asyncio.to_thread(_normalize_ref_wav_24k_mono, speaker_wav_bytes)
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                f"{safe_url.rstrip('/')}/refs/upload",
                headers={"Authorization": f"Bearer {token}", "User-Agent": "ai-dub-backend/1.0"},
                files={"speaker_wav": ("ref.wav", norm_ref, "audio/wav")},
            )
        if resp.status_code == 200:
            data = resp.json()
            ref_hash = str(data.get("ref_hash") or "").strip()
            return ref_hash or None
    except Exception:
        pass
    return None


async def synthesize_indextts(
    worker_url: str,
    worker_token: str,
    text: str,
    lang: str = "EN",
    speaker_wav_bytes: Optional[bytes] = None,
    emo_alpha: float = 0.55,
    duration_factor: float = 1.0,
    speaker_ref_hash: Optional[str] = None,
    speaker_gender: Optional[str] = None,
    speaker_index: int = 0,
    emo_audio_bytes: Optional[bytes] = None,
    emo_text: Optional[str] = None,
) -> tuple[bytes, float]:
    """Synthesize speech via user's Colab IndexTTS-2.5 worker with retries and WAV normalization."""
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

    form_data: dict[str, str] = {
        "text": clean_text,
        "lang": lang_code,
        "emo_alpha": str(max(0.0, min(1.0, float(emo_alpha)))),
        "duration_factor": str(max(0.7, min(1.4, float(duration_factor)))),
        "speaker_index": str(max(0, int(speaker_index))),
    }
    if speaker_gender:
        form_data["speaker_gender"] = speaker_gender
    if speaker_ref_hash:
        form_data["speaker_ref_hash"] = speaker_ref_hash
    if emo_text and emo_text.strip():
        form_data["emo_text"] = emo_text.strip()[:120]

    norm_ref = (
        None
        if speaker_ref_hash
        else (await asyncio.to_thread(_normalize_ref_wav_24k_mono, speaker_wav_bytes) if speaker_wav_bytes else None)
    )
    norm_emo = (
        await asyncio.to_thread(_normalize_ref_wav_24k_mono, emo_audio_bytes)
        if emo_audio_bytes and len(emo_audio_bytes) > 1000
        else None
    )

    resp: Optional[httpx.Response] = None
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        if attempt > 0:
            await asyncio.sleep(1.0 * (2 ** (attempt - 1)))
        files_dict: dict[str, tuple[str, bytes, str]] = {}
        if norm_ref:
            files_dict["speaker_wav"] = ("ref.wav", norm_ref, "audio/wav")
        if norm_emo:
            files_dict["emo_audio"] = ("emo.wav", norm_emo, "audio/wav")
        files = files_dict or None
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(
                    f"{safe_url.rstrip('/')}/synthesize",
                    headers={"Authorization": f"Bearer {token}", "User-Agent": "ai-dub-backend/1.0"},
                    data=form_data,
                    files=files,
                )
            if resp.status_code in (502, 503, 504) and attempt < 2:
                print(
                    f"[COLAB_WORKER] /synthesize transient HTTP {resp.status_code} (attempt {attempt + 1}/3): {resp.text[:250]}",
                    flush=True,
                )
                continue
            break
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            last_exc = exc
            print(
                f"[COLAB_WORKER] /synthesize {type(exc).__name__} (attempt {attempt + 1}/3): {exc}",
                flush=True,
            )
            if attempt < 2:
                continue
            if isinstance(exc, httpx.TimeoutException):
                raise HTTPException(
                    status_code=504,
                    detail="Colab GPU worker synthesis timed out after 90s.",
                ) from exc
            raise HTTPException(
                status_code=502,
                detail="Colab GPU tunnel is unreachable or disconnected. Reconnect in Settings or switch to Deepgram.",
            ) from exc

    if resp is None:
        raise HTTPException(
            status_code=502,
            detail=f"Colab GPU tunnel failed ({type(last_exc).__name__ if last_exc else 'unknown'}).",
        )

    if resp.status_code != 200:
        err_text = resp.text[:350]
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and err_json.get("detail"):
                err_text = str(err_json["detail"])[:350]
        except Exception:
            pass
        print(f"[COLAB_WORKER] /synthesize failed HTTP {resp.status_code}: {err_text}", flush=True)
        if resp.status_code in (401, 403):
            raise HTTPException(status_code=resp.status_code, detail="Colab worker rejected the bearer token. Check Settings.")
        if resp.status_code in (502, 503, 504):
            raise HTTPException(
                status_code=502,
                detail=f"Colab GPU tunnel returned HTTP {resp.status_code}: {err_text}",
            )
        raise HTTPException(
            status_code=502,
            detail=f"Colab GPU worker synthesis failed (HTTP {resp.status_code}): {err_text}",
        )

    hdrs = getattr(resp, "headers", None) or {}
    emo_hdr = hdrs.get("x-dub-emo-applied")
    if emo_hdr is not None:
        print(f"[COLAB_WORKER] synth ok emo_applied={emo_hdr} ref={hdrs.get('x-dub-ref-hash', '')}", flush=True)
    return ensure_wav_bytes(resp.content)
