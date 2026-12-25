"""Deepgram Flux TTS synthesis service with pause-marker validation, >2k-char chunking & WAV stitching."""

import asyncio
import io
import re
import time
import wave
from typing import Optional

import httpx
from fastapi import HTTPException

from app.services.gemini_service import compute_wav_duration, ensure_wav_bytes

DEEPGRAM_FLUX_URL = "https://api.deepgram.com/v2/speak"
MAX_CHUNK_CHARS = 1900
MAX_PAUSES_PER_CHUNK = 8
MAX_PAUSES_PER_PAGE = 4

DEFAULT_FLUX_VOICE = "flux-cliff-en"
DEFAULT_FLUX_SPEED = 1.0

# Calm, humanoid storytelling voices ordered by natural clarity
DEEPGRAM_FLUX_VOICES: list[dict[str, str]] = [
    {"id": "flux-cliff-en", "name": "Cliff — American Male", "trait": "Deep & confident (Default)"},
    {"id": "flux-tanner-en", "name": "Tanner — British Male", "trait": "Calm & confident"},
    {"id": "flux-wade-en", "name": "Wade — American Male", "trait": "Warm & friendly"},
    {"id": "flux-wes-en", "name": "Wes — American Male", "trait": "Thoughtful & engaging"},
    {"id": "flux-naveen-en", "name": "Naveen — Indian Male", "trait": "Calm & professional"},
    {"id": "flux-sean-en", "name": "Sean — British Male", "trait": "Friendly & calming narrator"},
    {"id": "flux-conor-en", "name": "Conor — Irish Male", "trait": "Confident & deep"},
    {"id": "flux-elise-en", "name": "Elise — American Female", "trait": "Clear & calm"},
    {"id": "flux-kelsey-en", "name": "Kelsey — American Female", "trait": "Calm & empathetic"},
    {"id": "flux-priya-en", "name": "Priya — Indian Female", "trait": "Reassuring & calm"},
    {"id": "flux-meena-en", "name": "Meena — Indian Female", "trait": "Warm & reassuring"},
    {"id": "flux-sharon-en", "name": "Sharon — Australian Female", "trait": "Formal & calm"},
]

_PAUSE_PATTERN = re.compile(
    r"\\?\{\s*pause\s*:\s*(?:\{\s*duration_ms\s*:\s*(\d+)\s*\}|(\d+(?:\.\d+)?)\s*(ms|s))\s*\\?\}",
    re.IGNORECASE,
)
_CANONICAL_PAUSE_RE = re.compile(r"\{pause:\{duration_ms:\d+\}\}")


def _snap_pause_ms(raw_ms: float) -> int:
    """Clamp pause duration to 500..3000 ms and snap to nearest 100 ms grid."""
    clamped = max(500.0, min(3000.0, raw_ms))
    snapped = int(round(clamped / 100.0) * 100)
    return max(500, min(3000, snapped))


def normalize_flux_pauses(text: str) -> str:
    """
    Preserve & normalize Deepgram Flux pause markers to {pause:{duration_ms:N}},
    strip legacy <...> tags, collapse adjacent pauses, and cap at 8 pauses per chunk later.
    """
    if not text:
        return ""
    # Strip unsupported angle-bracket tags
    cleaned = re.sub(r"<[^>]+>", " ", text)

    def _replace_pause(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            ms = float(m.group(1))
        else:
            val = float(m.group(2))
            unit = (m.group(3) or "ms").lower()
            ms = val * 1000.0 if unit == "s" else val
        return f" {{pause:{{duration_ms:{_snap_pause_ms(ms)}}}}} "

    cleaned = _PAUSE_PATTERN.sub(_replace_pause, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Collapse adjacent pauses, drop comma/mid-clause pauses, and cap at MAX_PAUSES_PER_PAGE
    parts = re.split(r"(\{pause:\{duration_ms:\d+\}\})", cleaned)
    out_tokens: list[str] = []
    last_was_pause = False
    kept_pauses = 0
    for part in parts:
        tok = part.strip()
        if not tok:
            continue
        if _CANONICAL_PAUSE_RE.fullmatch(tok):
            if not out_tokens:
                # Avoid leading pause with no preceding speech
                continue
            if last_was_pause:
                # Merge with previous pause (keep max)
                prev_ms = int(re.search(r"(\d+)", out_tokens[-1]).group(1))  # type: ignore[union-attr]
                cur_ms = int(re.search(r"(\d+)", tok).group(1))  # type: ignore[union-attr]
                out_tokens[-1] = f"{{pause:{{duration_ms:{max(prev_ms, cur_ms)}}}}}"
            else:
                prev_text = out_tokens[-1].rstrip()
                # Drop pauses placed immediately after commas or mid-clause (non-sentence-ending)
                if not prev_text or not re.search(r"[.!?][\"'”’\)]*$", prev_text):
                    continue
                if kept_pauses >= MAX_PAUSES_PER_PAGE:
                    continue
                out_tokens.append(tok)
                last_was_pause = True
                kept_pauses += 1
        else:
            # Strip any non-pause curly braces (code blocks, JSON, math sets, malformed tags)
            safe_text = tok.replace("{", " ").replace("}", " ")
            safe_text = re.sub(r"\s+", " ", safe_text).strip()
            if safe_text:
                out_tokens.append(safe_text)
                last_was_pause = False

    if out_tokens and _CANONICAL_PAUSE_RE.fullmatch(out_tokens[-1]):
        out_tokens.pop()

    return " ".join(out_tokens).strip()


def _cap_pauses_in_chunk(chunk: str, max_pauses: int = MAX_PAUSES_PER_CHUNK) -> str:
    """Ensure a single chunk has at most max_pauses pause markers."""
    count = 0

    def _keep(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return m.group(0) if count <= max_pauses else ""

    res = _CANONICAL_PAUSE_RE.sub(_keep, chunk)
    return re.sub(r"\s+", " ", res).strip()


def strip_inline_cues(text: str) -> str:
    """Legacy alias: normalize Flux pause markers while removing unsupported angle-bracket tags."""
    return normalize_flux_pauses(text)


def split_text_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split normalized text at sentence boundaries into chunks <= max_chars without splitting {pause:...} markers."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [_cap_pauses_in_chunk(clean)]

    sentences = re.split(r"(?<=[.!?])\s+", clean)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if current:
                chunks.append(_cap_pauses_in_chunk(current))
                current = ""
            words = sent.split(" ")
            buf = ""
            for w in words:
                if len(w) > max_chars:
                    if buf:
                        chunks.append(_cap_pauses_in_chunk(buf))
                        buf = ""
                    for i in range(0, len(w), max_chars):
                        chunks.append(_cap_pauses_in_chunk(w[i : i + max_chars]))
                elif not buf:
                    buf = w
                elif len(buf) + 1 + len(w) <= max_chars:
                    buf = f"{buf} {w}"
                else:
                    chunks.append(_cap_pauses_in_chunk(buf))
                    buf = w
            if buf:
                current = buf
            continue

        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            chunks.append(_cap_pauses_in_chunk(current))
            current = sent

    if current:
        chunks.append(_cap_pauses_in_chunk(current))
    return [c for c in chunks if c]


def _clamp_speed(speed: float, has_pauses: bool = False) -> float:
    upper = 1.15 if has_pauses else 1.5
    clamped = max(0.5, min(upper, float(speed)))
    return round(round(clamped / 0.05) * 0.05, 2)


def _stitch_wav_chunks(wav_list: list[bytes]) -> tuple[bytes, float]:
    """Repair streaming WAV headers on each chunk and concatenate PCM frames into one 24kHz mono WAV."""
    if len(wav_list) == 1:
        return ensure_wav_bytes(wav_list[0])

    pcm_parts: list[bytes] = []
    sample_rate = 24000
    channels = 1
    sample_width = 2

    for idx, raw_chunk in enumerate(wav_list):
        fixed_wav, _ = ensure_wav_bytes(raw_chunk)
        with wave.open(io.BytesIO(fixed_wav), "rb") as wf:
            if idx == 0:
                sample_rate = wf.getframerate() or 24000
                channels = wf.getnchannels() or 1
                sample_width = wf.getsampwidth() or 2
            pcm_parts.append(wf.readframes(wf.getnframes()))

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(pcm_parts))

    combined = out_buf.getvalue()
    return combined, compute_wav_duration(combined)


async def _synthesize_single_chunk(
    client: httpx.AsyncClient,
    api_key: str,
    chunk_text: str,
    voice_id: str,
    speed: float,
    expressivity: Optional[int],
) -> tuple[bytes, dict[str, str]]:
    chunk_has_pauses = bool(_CANONICAL_PAUSE_RE.search(chunk_text))
    clamped_speed = _clamp_speed(speed, has_pauses=chunk_has_pauses)

    params: dict[str, str | float | int] = {
        "model": voice_id,
        "speed": clamped_speed,
        "encoding": "linear16",
        "container": "wav",
        "sample_rate": 24000,
        "normalize_volume": "true",
    }
    if expressivity is not None:
        params["expressivity"] = max(-2, min(2, int(expressivity)))

    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
    }

    last_exc: Optional[Exception] = None
    resp: Optional[httpx.Response] = None
    for attempt in range(3):
        active_client = client
        owns_client = False
        if attempt > 0:
            await asyncio.sleep(0.6 * (2 ** (attempt - 1)))
            active_client = httpx.AsyncClient(timeout=60.0)
            owns_client = True
        try:
            resp = await active_client.post(DEEPGRAM_FLUX_URL, params=params, headers=headers, json={"text": chunk_text})
            if resp.status_code == 400 and "BREAK_SYNTAX_INVALID" in (resp.text or ""):
                stripped_chunk = re.sub(r"\{[^{}]*\}", " ", chunk_text).replace("{", " ").replace("}", " ")
                stripped_chunk = re.sub(r"\s+", " ", stripped_chunk).strip() or "..."
                resp = await active_client.post(
                    DEEPGRAM_FLUX_URL,
                    params=params,
                    headers=headers,
                    json={"text": stripped_chunk},
                )
            if resp.status_code in (400, 422) and ("expressivity" in params or "container" in params):
                fallback_params: dict[str, str | float | int] = {
                    "model": voice_id,
                    "speed": clamped_speed,
                    "encoding": "linear16",
                    "sample_rate": 24000,
                }
                resp = await active_client.post(
                    DEEPGRAM_FLUX_URL,
                    params=fallback_params,
                    headers=headers,
                    json={"text": chunk_text},
                )
            if (resp.status_code in (408, 429) or resp.status_code >= 500) and attempt < 2:
                continue
            break
        except (httpx.RemoteProtocolError, httpx.TimeoutException, httpx.RequestError) as exc:
            last_exc = exc
            if attempt >= 2:
                raise HTTPException(
                    status_code=502,
                    detail="Voice synthesis connection was interrupted. Please retry.",
                ) from exc
        finally:
            if owns_client:
                await active_client.aclose()

    if resp is None:
        raise HTTPException(
            status_code=502,
            detail=f"Voice synthesis failed after retries ({type(last_exc).__name__ if last_exc else 'network error'}).",
        )

    if resp.status_code >= 400:
        body_text = (resp.text or "").strip()[:500]
        detail = f"HTTP {resp.status_code}: {body_text}" if body_text else f"HTTP {resp.status_code}"
        raise HTTPException(status_code=502, detail=f"Voice synthesis failed ({detail})")

    if not resp.content:
        raise HTTPException(status_code=502, detail="Deepgram Flux TTS returned empty audio.")

    resp_headers = getattr(resp, "headers", {}) or {}
    dg_meta = {
        "dg-breaks-applied": resp_headers.get("dg-breaks-applied", "0"),
        "dg-char-count": resp_headers.get("dg-char-count", str(len(chunk_text))),
        "dg-warnings": resp_headers.get("dg-warnings", ""),
    }
    return resp.content, dg_meta


async def synthesize_deepgram_flux_detailed(
    api_key: str,
    script: str,
    voice_id: str = DEFAULT_FLUX_VOICE,
    speed: float = DEFAULT_FLUX_SPEED,
    expressivity: Optional[int] = None,
    page_number: int = 1,
) -> tuple[bytes, float, dict[str, str]]:
    """Synthesize spoken audio via Deepgram Flux v2/speak and return (wav_bytes, duration_sec, dg_headers)."""
    t0 = time.perf_counter()
    normalized = normalize_flux_pauses(script)
    if not normalized:
        raise HTTPException(status_code=400, detail="Cannot synthesize empty narration script.")

    chunks = split_text_chunks(normalized, max_chars=MAX_CHUNK_CHARS)
    selected_voice = voice_id.strip() or DEFAULT_FLUX_VOICE

    wav_chunks: list[bytes] = []
    total_breaks = 0
    total_dg_chars = 0
    warnings: list[str] = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        for chunk in chunks:
            raw_bytes, meta = await _synthesize_single_chunk(
                client=client,
                api_key=api_key,
                chunk_text=chunk,
                voice_id=selected_voice,
                speed=speed,
                expressivity=expressivity,
            )
            wav_chunks.append(raw_bytes)
            try:
                total_breaks += int(meta.get("dg-breaks-applied") or 0)
            except ValueError:
                pass
            try:
                total_dg_chars += int(meta.get("dg-char-count") or 0)
            except ValueError:
                pass
            if meta.get("dg-warnings"):
                warnings.append(meta["dg-warnings"])

    wav_bytes, duration_sec = _stitch_wav_chunks(wav_chunks)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    agg_meta = {
        "dg-breaks-applied": str(total_breaks),
        "dg-char-count": str(total_dg_chars),
        "dg-warnings": "; ".join(warnings),
    }
    print(
        f"[DEEPGRAM] page={page_number} chars={len(normalized)} chunks={len(chunks)} "
        f"dg-breaks-applied={total_breaks} dg-char-count={total_dg_chars} dg-warnings={agg_meta['dg-warnings']!r} "
        f"elapsed_ms={elapsed_ms} wav_bytes={len(wav_bytes)} duration_sec={duration_sec}",
        flush=True,
    )
    return wav_bytes, duration_sec, agg_meta


async def synthesize_deepgram_flux(
    api_key: str,
    script: str,
    voice_id: str = DEFAULT_FLUX_VOICE,
    speed: float = DEFAULT_FLUX_SPEED,
    expressivity: Optional[int] = None,
    page_number: int = 1,
) -> tuple[bytes, float]:
    """Backwards-compatible wrapper returning (wav_bytes, duration_sec)."""
    wav_bytes, duration_sec, _ = await synthesize_deepgram_flux_detailed(
        api_key=api_key,
        script=script,
        voice_id=voice_id,
        speed=speed,
        expressivity=expressivity,
        page_number=page_number,
    )
    return wav_bytes, duration_sec
