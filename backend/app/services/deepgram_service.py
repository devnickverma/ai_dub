"""Deepgram Flux TTS synthesis service with pause-marker validation, >2k-char chunking & WAV stitching."""

import asyncio
import hashlib
import io
import random
import re
import time
import wave
from typing import Optional

import httpx
from fastapi import HTTPException

from app.core.config import settings
from app.services.gemini_service import compute_wav_duration, ensure_wav_bytes

DEEPGRAM_AURA2_URL = "https://api.deepgram.com/v1/speak"
DEEPGRAM_FLUX_URL = "https://api.deepgram.com/v2/speak"
MAX_CHUNK_CHARS = 1900
MAX_PAUSES_PER_CHUNK = 8
MAX_PAUSES_PER_PAGE = 4

DEFAULT_AURA2_VOICE = "aura-2-thalia-en"
DEFAULT_FLUX_VOICE = DEFAULT_AURA2_VOICE
DEFAULT_FEMALE_VOICE = "aura-2-thalia-en"
DEFAULT_MALE_VOICE = "aura-2-apollo-en"
DEFAULT_FLUX_SPEED = 1.0

# Verified 32-voice Deepgram Aura-2 (/v1/speak) roster (16 Female, 16 Male)
DEEPGRAM_AURA2_VOICES: list[dict[str, str]] = [
    {"id": "aura-2-thalia-en", "name": "Thalia — American Female", "trait": "Clear, warm narrator (Default)"},
    {"id": "aura-2-luna-en", "name": "Luna — American Female", "trait": "Soft, natural"},
    {"id": "aura-2-asteria-en", "name": "Asteria — American Female", "trait": "Crisp, expressive"},
    {"id": "aura-2-athena-en", "name": "Athena — British Female", "trait": "Polished, editorial"},
    {"id": "aura-2-hera-en", "name": "Hera — American Female", "trait": "Smooth, documentary"},
    {"id": "aura-2-andromeda-en", "name": "Andromeda — American Female", "trait": "Bright, conversational"},
    {"id": "aura-2-helena-en", "name": "Helena — American Female", "trait": "Caring, friendly"},
    {"id": "aura-2-aurora-en", "name": "Aurora — American Female", "trait": "Expressive, luminous"},
    {"id": "aura-2-iris-en", "name": "Iris — American Female", "trait": "Warm, articulate"},
    {"id": "aura-2-juno-en", "name": "Juno — American Female", "trait": "Confident, modern"},
    {"id": "aura-2-minerva-en", "name": "Minerva — American Female", "trait": "Thoughtful, scholarly"},
    {"id": "aura-2-phoebe-en", "name": "Phoebe — American Female", "trait": "Energetic, upbeat"},
    {"id": "aura-2-vesta-en", "name": "Vesta — American Female", "trait": "Gentle, reassuring"},
    {"id": "aura-2-cora-en", "name": "Cora — American Female", "trait": "Clear, direct"},
    {"id": "aura-2-ophelia-en", "name": "Ophelia — American Female", "trait": "Poetic, expressive"},
    {"id": "aura-2-pandora-en", "name": "Pandora — British Female", "trait": "Crisp, engaging"},
    {"id": "aura-2-apollo-en", "name": "Apollo — American Male", "trait": "Natural, all-rounder (Male Default)"},
    {"id": "aura-2-orion-en", "name": "Orion — American Male", "trait": "Calm, authoritative"},
    {"id": "aura-2-arcas-en", "name": "Arcas — American Male", "trait": "Warm, conversational"},
    {"id": "aura-2-aries-en", "name": "Aries — American Male", "trait": "Warm, energetic"},
    {"id": "aura-2-zeus-en", "name": "Zeus — American Male", "trait": "Deep, dramatic"},
    {"id": "aura-2-odysseus-en", "name": "Odysseus — American Male", "trait": "Calm, storytelling"},
    {"id": "aura-2-draco-en", "name": "Draco — British Male", "trait": "Bold, theatrical"},
    {"id": "aura-2-hermes-en", "name": "Hermes — American Male", "trait": "Brisk, informative"},
    {"id": "aura-2-hyperion-en", "name": "Hyperion — Australian Male", "trait": "Warm, steady"},
    {"id": "aura-2-jupiter-en", "name": "Jupiter — American Male", "trait": "Rich, resonant"},
    {"id": "aura-2-mars-en", "name": "Mars — American Male", "trait": "Firm, commanding"},
    {"id": "aura-2-neptune-en", "name": "Neptune — American Male", "trait": "Smooth, measured"},
    {"id": "aura-2-orpheus-en", "name": "Orpheus — American Male", "trait": "Confident, trustworthy"},
    {"id": "aura-2-saturn-en", "name": "Saturn — American Male", "trait": "Deep, grounded"},
    {"id": "aura-2-atlas-en", "name": "Atlas — American Male", "trait": "Strong, narrator"},
    {"id": "aura-2-pluto-en", "name": "Pluto — American Male", "trait": "Low, dramatic"},
]
DEEPGRAM_FLUX_VOICES = DEEPGRAM_AURA2_VOICES

VALID_AURA2_VOICE_IDS: set[str] = {v["id"] for v in DEEPGRAM_AURA2_VOICES}
VALID_FLUX_VOICE_IDS = VALID_AURA2_VOICE_IDS

LEGACY_VOICE_GENDER_MAP: dict[str, str] = {
    # Legacy Flux IDs -> same-gender verified Aura-2 IDs
    "flux-sienna-en": DEFAULT_FEMALE_VOICE,
    "flux-jess-en": "aura-2-andromeda-en",
    "flux-heather-en": "aura-2-hera-en",
    "flux-hannah-en": "aura-2-asteria-en",
    "flux-florence-en": "aura-2-athena-en",
    "flux-priya-en": "aura-2-luna-en",
    "flux-luna-en": "aura-2-luna-en",
    "flux-elise-en": DEFAULT_FEMALE_VOICE,
    "flux-kelsey-en": "aura-2-asteria-en",
    "flux-meena-en": "aura-2-luna-en",
    "flux-sharon-en": "aura-2-athena-en",
    "flux-jordan-en": DEFAULT_MALE_VOICE,
    "flux-wade-en": "aura-2-arcas-en",
    "flux-cole-en": "aura-2-aries-en",
    "flux-warren-en": "aura-2-odysseus-en",
    "flux-rohan-en": "aura-2-aries-en",
    "flux-cliff-en": "aura-2-zeus-en",
    "flux-tanner-en": "aura-2-odysseus-en",
    "flux-sean-en": "aura-2-odysseus-en",
    "flux-naveen-en": "aura-2-aries-en",
    "flux-wes-en": DEFAULT_MALE_VOICE,
    "flux-conor-en": "aura-2-zeus-en",
    # Legacy Aura-1 female IDs
    "aura-asteria-en": "aura-2-asteria-en",
    "aura-luna-en": "aura-2-luna-en",
    "aura-stella-en": "aura-2-andromeda-en",
    "aura-athena-en": "aura-2-athena-en",
    "aura-hera-en": "aura-2-hera-en",
    # Legacy Aura-1 male IDs
    "aura-orion-en": "aura-2-orion-en",
    "aura-arcas-en": "aura-2-arcas-en",
    "aura-perseus-en": "aura-2-aries-en",
    "aura-angus-en": "aura-2-odysseus-en",
    "aura-orpheus-en": "aura-2-zeus-en",
    "aura-helios-en": "aura-2-odysseus-en",
    "aura-zeus-en": "aura-2-zeus-en",
}


def resolve_tts_voice_id(voice_id: Optional[str], preferred_gender: Optional[str] = None) -> str:
    """Resolve any saved/legacy voice ID strictly to a verified Deepgram Aura-2 voice of the same gender."""
    raw = (voice_id or "").strip().lower()
    if raw in VALID_AURA2_VOICE_IDS:
        return raw
    if raw in LEGACY_VOICE_GENDER_MAP:
        return LEGACY_VOICE_GENDER_MAP[raw]
    if preferred_gender == "male":
        return DEFAULT_MALE_VOICE
    if preferred_gender == "female":
        return DEFAULT_FEMALE_VOICE
    if any(tok in raw for tok in ("luna", "asteria", "stella", "athena", "hera", "thalia", "sienna", "jess", "heather", "hannah", "florence", "priya", "elise", "kelsey", "meena", "sharon", "female")):
        return DEFAULT_FEMALE_VOICE
    if any(tok in raw for tok in ("orion", "arcas", "perseus", "angus", "orpheus", "helios", "zeus", "apollo", "jordan", "wade", "cole", "warren", "rohan", "cliff", "tanner", "sean", "naveen", "conor", "wes", "male")):
        return DEFAULT_MALE_VOICE
    return DEFAULT_AURA2_VOICE


resolve_flux_voice_id = resolve_tts_voice_id

_PAUSE_PATTERN = re.compile(
    r"\\?\{\s*pause\s*:\s*(?:\{\s*duration_ms\s*:\s*(\d+)\s*\}|(\d+(?:\.\d+)?)\s*(ms|s))\s*\\?\}",
    re.IGNORECASE,
)
_CANONICAL_PAUSE_RE = re.compile(r"\{pause:\{duration_ms:\d+\}\}")
_TTS_SEMAPHORE: Optional[asyncio.Semaphore] = None
_TTS_SEMAPHORE_LIMIT: int = 0


def _get_tts_semaphore() -> asyncio.Semaphore:
    global _TTS_SEMAPHORE, _TTS_SEMAPHORE_LIMIT
    limit = settings.effective_deepgram_tts_concurrency
    if _TTS_SEMAPHORE is None or _TTS_SEMAPHORE_LIMIT != limit:
        _TTS_SEMAPHORE = asyncio.Semaphore(limit)
        _TTS_SEMAPHORE_LIMIT = limit
    return _TTS_SEMAPHORE


def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    try:
        sec = float(header_val.strip())
        if sec > 0:
            return min(15.0, sec)
    except ValueError:
        pass
    return None


def compute_tts_cache_key(
    script: str,
    voice_id: str,
    speed: float,
    expressivity: Optional[int],
) -> str:
    """Compute a deterministic SHA-256 key for TTS audio reuse across retries."""
    normalized = normalize_flux_pauses(script)
    resolved_voice = resolve_flux_voice_id(voice_id)
    expr_val = 0 if expressivity is None else max(-2, min(2, int(expressivity)))
    payload = f"{resolved_voice}|{float(speed):.2f}|{expr_val}|{normalized}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def _make_silence_wav(duration_ms: int, sample_rate: int = 24000) -> bytes:
    """Create a 24 kHz mono 16-bit PCM silence WAV of duration_ms."""
    n_samples = max(1, int(round(sample_rate * (max(50, duration_ms) / 1000.0))))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    return buf.getvalue()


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

    endpoint = DEEPGRAM_AURA2_URL if voice_id.startswith("aura-") else DEEPGRAM_FLUX_URL
    payload_text = chunk_text
    if voice_id.startswith("aura-"):
        payload_text = re.sub(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}", " ", payload_text)
        payload_text = re.sub(r"\s+", " ", payload_text).strip() or "..."
        params = {
            "model": voice_id,
            "encoding": "linear16",
            "container": "wav",
            "sample_rate": 24000,
        }
    else:
        params = {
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
    next_delay: Optional[float] = None
    for attempt in range(4):
        active_client = client
        owns_client = False
        if attempt > 0:
            delay = next_delay if next_delay is not None else (0.6 * (2 ** (attempt - 1)) + random.uniform(0.05, 0.35))
            await asyncio.sleep(delay)
            next_delay = None
            active_client = httpx.AsyncClient(timeout=60.0)
            owns_client = True
        try:
            resp = await active_client.post(endpoint, params=params, headers=headers, json={"text": payload_text})
            if resp.status_code == 400 and (
                "BREAK_SYNTAX_INVALID" in (resp.text or "")
                or "MODEL_DOES_NOT_SUPPORT_INLINE_CONTROLS" in (resp.text or "")
            ):
                stripped_chunk = re.sub(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}", " ", payload_text).replace("{", " ").replace("}", " ")
                stripped_chunk = re.sub(r"\s+", " ", stripped_chunk).strip() or "..."
                resp = await active_client.post(
                    endpoint,
                    params=params,
                    headers=headers,
                    json={"text": stripped_chunk},
                )
            if resp.status_code in (400, 422) and ("expressivity" in params or "container" in params):
                fallback_params: dict[str, str | float | int] = {
                    "model": voice_id,
                    "encoding": "linear16",
                    "sample_rate": 24000,
                }
                resp = await active_client.post(
                    endpoint,
                    params=fallback_params,
                    headers=headers,
                    json={"text": payload_text},
                )
            if (resp.status_code in (408, 429) or resp.status_code >= 500) and attempt < 3:
                if resp.status_code == 429:
                    ra = _parse_retry_after(resp.headers.get("Retry-After"))
                    if ra is not None:
                        next_delay = ra + random.uniform(0.05, 0.25)
                continue
            break
        except (httpx.RemoteProtocolError, httpx.TimeoutException, httpx.RequestError) as exc:
            last_exc = exc
            if attempt >= 3:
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
    allow_raw_flux: bool = False,
) -> tuple[bytes, float, dict[str, str]]:
    """Synthesize spoken audio via Deepgram Aura-2 (/v1/speak) or Flux (/v2/speak) and return (wav_bytes, duration_sec, dg_headers)."""
    t0 = time.perf_counter()
    normalized = normalize_flux_pauses(script)
    if not normalized:
        raise HTTPException(status_code=400, detail="Cannot synthesize empty narration script.")

    chunks = split_text_chunks(normalized, max_chars=MAX_CHUNK_CHARS)
    raw_id = (voice_id or "").strip().lower()
    if allow_raw_flux and raw_id.startswith("flux-"):
        selected_voice = raw_id
    else:
        selected_voice = resolve_flux_voice_id(voice_id)

    wav_chunks: list[bytes] = []
    total_breaks = 0
    total_dg_chars = 0
    warnings: list[str] = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        for chunk in chunks:
            if selected_voice.startswith("aura-") and _CANONICAL_PAUSE_RE.search(chunk):
                parts = re.split(r"(\{pause:\{duration_ms:\d+\}\})", chunk)
                for part in parts:
                    tok = part.strip()
                    if not tok:
                        continue
                    m_pause = re.fullmatch(r"\{pause:\{duration_ms:(\d+)\}\}", tok)
                    if m_pause:
                        wav_chunks.append(_make_silence_wav(int(m_pause.group(1))))
                        total_breaks += 1
                        continue
                    async with _get_tts_semaphore():
                        raw_bytes, meta = await _synthesize_single_chunk(
                            client=client,
                            api_key=api_key,
                            chunk_text=tok,
                            voice_id=selected_voice,
                            speed=speed,
                            expressivity=expressivity,
                        )
                    wav_chunks.append(raw_bytes)
                    try:
                        total_dg_chars += int(meta.get("dg-char-count") or 0)
                    except ValueError:
                        pass
                    if meta.get("dg-warnings"):
                        warnings.append(meta["dg-warnings"])
                continue

            async with _get_tts_semaphore():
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


async def synthesize_deepgram_flux_mp3(
    api_key: str,
    script: str,
    voice_id: str = DEFAULT_FLUX_VOICE,
    speed: float = DEFAULT_FLUX_SPEED,
    expressivity: Optional[int] = 0,
    allow_raw_flux: bool = False,
) -> bytes:
    """Synthesize a short MP3 audition clip via Deepgram Aura-2 (/v1/speak) or Flux (/v2/speak)."""
    clean_text = normalize_flux_pauses(script)[:400].strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Cannot synthesize empty preview text.")

    raw_id = (voice_id or "").strip().lower()
    if allow_raw_flux and raw_id.startswith("flux-"):
        resolved_voice = raw_id
    else:
        resolved_voice = resolve_flux_voice_id(voice_id)

    clamped_speed = _clamp_speed(speed, has_pauses=False)
    is_aura = resolved_voice.startswith("aura-")
    endpoint = DEEPGRAM_AURA2_URL if is_aura else DEEPGRAM_FLUX_URL

    if is_aura:
        payload_text = re.sub(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}", " ", clean_text)
        payload_text = re.sub(r"\s+", " ", payload_text).strip() or "..."
        params: dict[str, str | float | int] = {
            "model": resolved_voice,
            "encoding": "mp3",
        }
    else:
        payload_text = clean_text
        params = {
            "model": resolved_voice,
            "speed": clamped_speed,
            "encoding": "mp3",
        }
        if expressivity is not None:
            params["expressivity"] = max(-2, min(2, int(expressivity)))

    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(endpoint, params=params, headers=headers, json={"text": payload_text})
        if resp.status_code in (400, 422) and "expressivity" in params:
            fallback_params = {k: v for k, v in params.items() if k != "expressivity"}
            resp = await client.post(endpoint, params=fallback_params, headers=headers, json={"text": payload_text})

    if resp.status_code >= 400:
        detail = (resp.text or "").strip()[:300]
        raise HTTPException(status_code=502, detail=f"Deepgram preview failed ({resp.status_code}): {detail}")
    return resp.content


def _fmt_srt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_mmss_ms(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:05.2f}"


def _fmt_vtt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


async def transcribe_nova3(
    api_key: str,
    audio_bytes: bytes,
    content_type: str = "audio/mpeg",
    diarize: bool = True,
    language: str = "multi",
) -> dict[str, object]:
    """Transcribe audio/video bytes via Deepgram Nova-3 and return transcript, utterances, srt, vtt, txt."""
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio payload is empty.")

    params = {
        "model": "nova-3",
        "smart_format": "true",
        "utterances": "true",
        "punctuate": "true",
        "diarize": "true" if diarize else "false",
        "language": (language or "multi").strip() or "multi",
    }
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": content_type or "audio/mpeg",
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            "https://api.deepgram.com/v1/listen",
            params=params,
            headers=headers,
            content=audio_bytes,
        )
    if resp.status_code >= 400:
        detail = (resp.text or "").strip()[:300]
        raise HTTPException(status_code=502, detail=f"Deepgram Nova-3 STT failed ({resp.status_code}): {detail}")

    data = resp.json()
    results = data.get("results") or {}
    utts_raw = results.get("utterances") or []
    utterances: list[dict[str, object]] = []
    for idx, u in enumerate(utts_raw, start=1):
        spk = u.get("speaker")
        txt = (u.get("transcript") or "").strip()
        if not txt:
            continue
        utterances.append(
            {
                "index": idx,
                "start": float(u.get("start") or 0.0),
                "end": float(u.get("end") or 0.0),
                "speaker": f"Speaker {spk}" if (diarize and spk is not None) else None,
                "text": txt,
            }
        )

    if not utterances:
        channels = results.get("channels") or []
        alt = ((channels[0].get("alternatives") or [{}])[0]) if channels else {}
        full_txt = (alt.get("transcript") or "").strip()
        if full_txt:
            utterances.append({"index": 1, "start": 0.0, "end": 5.0, "speaker": None, "text": full_txt})

    srt_lines: list[str] = []
    vtt_lines: list[str] = ["WEBVTT\n\n"]
    txt_lines: list[str] = []
    ts_txt_lines: list[str] = []
    for idx, u in enumerate(utterances, start=1):
        prefix = f"[{u['speaker']}] " if u.get("speaker") else ""
        line_txt = f"{prefix}{u['text']}"
        spk_label = f"{u['speaker']}: " if u.get("speaker") else ""
        srt_lines.append(f"{idx}\n{_fmt_srt_ts(float(u['start']))} --> {_fmt_srt_ts(float(u['end']))}\n{line_txt}\n\n")
        vtt_lines.append(f"{_fmt_vtt_ts(float(u['start']))} --> {_fmt_vtt_ts(float(u['end']))}\n{line_txt}\n\n")
        txt_lines.append(line_txt)
        ts_txt_lines.append(f"[{_fmt_mmss_ms(float(u['start']))} -> {_fmt_mmss_ms(float(u['end']))}] {spk_label}{u['text']}")

    return {
        "transcript": "\n".join(txt_lines),
        "utterances": utterances,
        "srt": "".join(srt_lines),
        "vtt": "".join(vtt_lines),
        "txt": "\n".join(txt_lines),
        "timestamped_txt": "\n".join(ts_txt_lines),
    }
