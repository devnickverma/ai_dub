"""Quota-aware async Gemini/Gemma script & vision reader with per-model cooldowns and WAV utilities."""

import asyncio
import base64
import hashlib
import io
import re
import struct
import time
import wave
from typing import Any, Literal, Optional

from fastapi import HTTPException
from google import genai
from google.genai import types

SCRIPT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
ALLOWED_TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")

NarrationMode = Literal["auto", "exact", "clean", "manga"]

# Removed gemini-2.5-flash-lite (returns 404 NOT_FOUND for new users)
TEXT_VISION_FALLBACK_CHAIN: list[dict[str, Optional[str]]] = [
    {"model": "gemini-3.5-flash-lite", "thinking_level": "MINIMAL"},
    {"model": "gemini-3.1-flash-lite", "thinking_level": "MINIMAL"},
    {"model": "gemma-4-26b-a4b-it", "thinking_level": None},
    {"model": "gemma-4-31b-it", "thinking_level": None},
    {"model": "gemini-3.6-flash", "thinking_level": None},
    {"model": "gemini-3.8-flash", "thinking_level": None},
    {"model": "gemini-4-hydrogen", "thinking_level": "LOW"},
]

TEXT_MODEL_FALLBACKS: list[str] = [item["model"] for item in TEXT_VISION_FALLBACK_CHAIN if item["model"]]
FALLBACK_MODEL_NAMES: list[str] = TEXT_MODEL_FALLBACKS

_MODEL_COOLDOWNS: dict[tuple[str, str], float] = {}
HTTP_TIMEOUT_MS = 24_000
RETRY_ATTEMPTS = 1

GEMINI_VOICES: list[dict[str, str]] = [
    {"id": "Kore", "name": "Kore", "trait": "Firm"},
    {"id": "Charon", "name": "Charon", "trait": "Informative"},
    {"id": "Puck", "name": "Puck", "trait": "Upbeat"},
    {"id": "Zephyr", "name": "Zephyr", "trait": "Bright"},
    {"id": "Fenrir", "name": "Fenrir", "trait": "Excitable"},
    {"id": "Aoede", "name": "Aoede", "trait": "Breezy"},
    {"id": "Leda", "name": "Leda", "trait": "Youthful"},
    {"id": "Orus", "name": "Orus", "trait": "Firm"},
    {"id": "Iapetus", "name": "Iapetus", "trait": "Clear"},
    {"id": "Umbriel", "name": "Umbriel", "trait": "Easy-going"},
    {"id": "Algieba", "name": "Algieba", "trait": "Smooth"},
    {"id": "Despina", "name": "Despina", "trait": "Smooth"},
    {"id": "Algenib", "name": "Algenib", "trait": "Gravelly"},
    {"id": "Callirrhoe", "name": "Callirrhoe", "trait": "Easy-going"},
]


def _key_hash(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def clear_model_cooldowns() -> None:
    """Clear in-memory model cooldowns."""
    _MODEL_COOLDOWNS.clear()


def get_active_cooldowns_snapshot() -> dict[str, int]:
    """Return active model cooldown remaining seconds without exposing user/key identifiers."""
    now = time.monotonic()
    active: dict[str, int] = {}
    for (k, model_name), until in list(_MODEL_COOLDOWNS.items()):
        rem = int(until - now)
        if rem > 0:
            active[model_name] = max(active.get(model_name, 0), rem)
        else:
            _MODEL_COOLDOWNS.pop((k, model_name), None)
    return active


def _is_cooled_down(key_id: str, model_name: str) -> bool:
    until = _MODEL_COOLDOWNS.get((key_id, model_name), 0.0)
    if until <= time.monotonic():
        _MODEL_COOLDOWNS.pop((key_id, model_name), None)
        return False
    return True


def _set_cooldown(key_id: str, model_name: str, seconds: float) -> None:
    _MODEL_COOLDOWNS[(key_id, model_name)] = time.monotonic() + seconds


def _classify_genai_error(exc: Exception) -> tuple[str, float]:
    """Return ('auth' | 'recoverable' | 'fatal', cooldown_seconds)."""
    msg = repr(exc).lower()
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)

    if status_code in (401, 403) or any(
        tok in msg for tok in ("401", "403", "api_key_invalid", "invalid api key", "permission_denied", "permission denied")
    ):
        return "auth", 0.0

    is_daily = any(tok in msg for tok in ("per day", "daily", "rpd", "requests_per_day"))
    if status_code == 429 or "429" in msg or "resource_exhausted" in msg or "quota" in msg:
        return "recoverable", 600.0 if is_daily else 60.0

    if status_code in (404, 503, 504) or any(
        tok in msg
        for tok in ("503", "504", "404", "unavailable", "overloaded", "timeout", "timed out", "not_found", "unsupported")
    ):
        return "recoverable", 30.0

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "recoverable", 30.0

    return "fatal", 0.0


def _wrap_pcm_as_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1, sample_width: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _repair_streaming_riff_wav(raw_audio: bytes) -> bytes:
    """Fix streaming WAV headers (e.g. Deepgram 0x7FFFF000 / 0xFFFFFFFF data sizes)."""
    if len(raw_audio) < 44 or raw_audio[:4] != b"RIFF" or raw_audio[8:12] != b"WAVE":
        return raw_audio

    channels = 1
    sample_rate = 24000
    sample_width = 2
    pcm_data: Optional[bytes] = None

    pos = 12
    total = len(raw_audio)
    while pos + 8 <= total:
        chunk_id = raw_audio[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw_audio, pos + 4)[0]
        data_start = pos + 8
        if chunk_id == b"fmt " and data_start + 16 <= total:
            channels = struct.unpack_from("<H", raw_audio, data_start + 2)[0] or 1
            sample_rate = struct.unpack_from("<I", raw_audio, data_start + 4)[0] or 24000
            bits_per_sample = struct.unpack_from("<H", raw_audio, data_start + 14)[0] or 16
            sample_width = max(1, bits_per_sample // 8)
        elif chunk_id == b"data":
            if chunk_size >= total or abs((total - data_start) - chunk_size) > 16:
                pcm_data = raw_audio[data_start:total]
            else:
                return raw_audio
            break
        step = chunk_size + (chunk_size % 2)
        if step <= 0:
            break
        pos = data_start + step

    if pcm_data is not None:
        return _wrap_pcm_as_wav(pcm_data, sample_rate=sample_rate, channels=channels, sample_width=sample_width)
    return raw_audio


def compute_wav_duration(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return round(frames / float(rate), 3)
    except Exception:
        pass
    return 0.0


def ensure_wav_bytes(raw_audio: bytes) -> tuple[bytes, float]:
    if raw_audio[:4] == b"RIFF":
        wav_bytes = _repair_streaming_riff_wav(raw_audio)
    else:
        wav_bytes = _wrap_pcm_as_wav(raw_audio)
    return wav_bytes, compute_wav_duration(wav_bytes)


def build_async_genai_client(api_key: str) -> genai.Client:
    """Create a fast-fail GenAI client with explicit timeout and single retry attempt."""
    http_opts = types.HttpOptions(
        timeout=HTTP_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=RETRY_ATTEMPTS),
    )
    return genai.Client(api_key=api_key, http_options=http_opts)


async def _call_genai_async(
    client: genai.Client,
    model_name: str,
    contents: Any,
    thinking_level: Optional[str],
) -> str:
    """Native async Google GenAI call (plain text output, no JSON schema overhead)."""
    config_kwargs: dict[str, Any] = {}
    if thinking_level:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

    resp = await client.aio.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(**config_kwargs) if config_kwargs else None,
    )
    return (resp.text or "").strip()


async def generate_with_fallback(
    api_key: str,
    contents: Any,
    preferred_text_model: str = "auto",
    page_number: int = 0,
    dims: str = "-",
    jpeg_bytes: int = 0,
    raw_text_len: int = 0,
) -> tuple[str, str, list[dict[str, str]]]:
    """
    Execute native async generate_content across the quota-aware Gemini/Gemma fallback chain.
    Returns (response_text, model_used, fallback_attempts).
    """
    key_id = _key_hash(api_key)
    candidates = list(TEXT_VISION_FALLBACK_CHAIN)
    if preferred_text_model and preferred_text_model != "auto":
        matched = [c for c in candidates if c["model"] == preferred_text_model]
        rest = [c for c in candidates if c["model"] != preferred_text_model]
        candidates = matched + rest if matched else [{"model": preferred_text_model, "thinking_level": None}] + candidates

    attempts: list[dict[str, str]] = []
    client = build_async_genai_client(api_key)
    try:
        for cand in candidates:
            model_name = cand["model"] or SCRIPT_MODEL
            thinking_level = cand["thinking_level"]

            if _is_cooled_down(key_id, model_name):
                attempts.append({"model": model_name, "status": "skipped_cooldown"})
                print(
                    f"[PDF_SCRIPT] page={page_number} model={model_name} skipped (cooldown)",
                    flush=True,
                )
                continue

            t0 = time.perf_counter()
            try:
                text = await _call_genai_async(client, model_name, contents, thinking_level)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                attempts.append({"model": model_name, "status": "success", "ms": str(elapsed_ms)})
                print(
                    f"[PDF_SCRIPT] page={page_number} dims={dims} jpeg_bytes={jpeg_bytes} raw_text_len={raw_text_len} "
                    f"model={model_name} elapsed_ms={elapsed_ms} output_chars={len(text)}",
                    flush=True,
                )
                return text, model_name, attempts
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                err_detail = f"{type(exc).__name__}: {exc!r}"
                kind, cooldown_sec = _classify_genai_error(exc)
                print(
                    f"[PDF_SCRIPT] page={page_number} dims={dims} jpeg_bytes={jpeg_bytes} raw_text_len={raw_text_len} "
                    f"model={model_name} elapsed_ms={elapsed_ms} kind={kind} err={err_detail[:220]}",
                    flush=True,
                )
                if kind == "auth":
                    raise HTTPException(
                        status_code=401,
                        detail="Gemini API key was rejected (401/403). Please update your key in Settings.",
                    ) from exc
                if kind == "recoverable":
                    if cooldown_sec > 0:
                        _set_cooldown(key_id, model_name, cooldown_sec)
                    attempts.append({"model": model_name, "status": "fallback", "reason": err_detail[:140]})
                    continue
                attempts.append({"model": model_name, "status": "error", "reason": err_detail[:140]})
                raise HTTPException(status_code=502, detail=f"Script generation failed ({model_name}): {err_detail}") from exc
    finally:
        try:
            await client.aio.aclose()
        except Exception:
            pass

    raise HTTPException(
        status_code=502,
        detail=f"All models in fallback chain were unavailable or rate-limited: {attempts}",
    )


async def prepare_page_narration(
    api_key: str,
    raw_text: str,
    mode: NarrationMode = "auto",
    emotional_cues: bool = True,
    tone_hint: Optional[str] = None,
    page_image_bytes: Optional[bytes] = None,
    preferred_text_model: str = "auto",
    user_instruction: Optional[str] = None,
    previous_script: Optional[str] = None,
    page_number: int = 1,
    total_pages: int = 1,
    doc_title: str = "",
    content_type: str = "auto",
    dims: str = "-",
) -> tuple[str, str, str, str, list[dict[str, str]]]:
    """
    Prepare spoken narration plain-text script via quota-aware async Gemini/Gemma fallback chain.
    Returns (narration_script, emotion_style, status, model_used, fallback_attempts).
    """
    clean_raw = (raw_text or "").strip()
    effective_mode: Literal["exact", "clean", "manga"]
    use_vision = False

    effective_type = content_type if content_type in ("manga", "notes", "report", "exact") else mode

    if effective_type == "manga" or mode == "manga":
        effective_mode = "manga"
        use_vision = page_image_bytes is not None
    elif effective_type == "exact" or mode == "exact":
        effective_mode = "exact"
        use_vision = len(clean_raw) < 25 and page_image_bytes is not None
    elif mode == "clean":
        effective_mode = "clean"
        use_vision = len(clean_raw) < 25 and page_image_bytes is not None
    else:  # auto
        if len(clean_raw) >= 25:
            effective_mode = "clean"
            use_vision = False
        else:
            effective_mode = "manga" if page_image_bytes is not None else "clean"
            use_vision = page_image_bytes is not None

    if not use_vision and not clean_raw:
        return "", "warm, clear, engaging audiobook narrator", "no_content", "none", []

    has_user_instruction = bool(user_instruction and user_instruction.strip())
    title_ctx = f"Document: '{doc_title.strip()}'. " if doc_title and doc_title.strip() else ""
    page_ctx = f"{title_ctx}Page {page_number} of {max(1, total_pages)}."

    if effective_mode == "exact":
        mode_rules = (
            "MODE: EXACT. Preserve the exact wording word-for-word (fix broken hyphenated line-wraps and strip isolated page numbers). "
            "Do NOT add filler words, commentary, or pauses."
        )
    elif effective_mode == "manga":
        skip_rule = (
            "If the user instruction asks to skip unnecessary info and move on, output a brief 1-line natural bridge instead of SKIP_PAGE."
            if has_user_instruction
            else "If this page is purely copyright/legal fine print, publisher addresses, ISBN/barcode, or a pure translator/letterer credit dump with no story content, reply with exactly: SKIP_PAGE"
        )
        cover_rule = (
            "Since this is Page 1 (Cover/Title Page), give a short, energetic 1-2 sentence hook (<= 60 words), e.g., "
            "\"Hey, today we're diving into [Title]... Let's get right into it!\" "
            if page_number == 1 and not has_user_instruction
            else ""
        )
        mode_rules = (
            "MODE: YOUTUBE MANGA / STORY NARRATOR. Act like an engaging, natural YouTube manga/story narrator — NOT a screen reader.\n"
            "- NEVER read aloud ISBNs, copyright blocks, publisher addresses, barcodes, page numbers, table-of-contents metadata, credit dumps, or tiny legal fine print.\n"
            f"- {cover_rule}"
            "- For author notes / front-matter / bonus pages, summarize in 1 crisp sentence max (<= 60 words) unless the user instruction asks for full reading.\n"
            f"- {skip_rule}\n"
            "- For story/dialogue pages (<= 180 words): narrate panel action briefly in right-to-left top-to-bottom order and voice dialogue naturally with conversational rhythm, "
            "light filler words ('Wait—', 'Oh,', 'Now look at this,', 'Well,', 'Honestly,'), short punchy sentences, ellipses (...), exclamation marks, and 1 to 4 Deepgram Flux pause markers "
            "using exact syntax {pause:{duration_ms:700}} (duration 500 to 3000 in 100ms steps, never two adjacent pauses).\n"
            "- If the page has zero readable text or dialogue (pure blank/silent art), reply with exactly: NO_CONTENT"
        )
    else:  # clean
        mode_rules = (
            "MODE: CLEAN AUDIOBOOK (<= 180 words unless document is longer). Rewrite into smooth, natural spoken narration: "
            "remove running headers, footers, page numbers, and table clutter; expand symbols ('&' -> 'and', '%' -> 'percent'). "
            "Keep text accurate without adding filler words; you may add 1-2 subtle {pause:{duration_ms:600}} markers at major section breaks."
        )

    instruction_block = (
        f"\nUSER INSTRUCTION (PRIORITY): {user_instruction.strip()}"
        if has_user_instruction
        else ""
    )
    prev_block = (
        f"\nPREVIOUS SCRIPT CONTEXT: {previous_script.strip()}"
        if previous_script and previous_script.strip() and has_user_instruction
        else ""
    )

    prompt = (
        f"Context: {page_ctx}\n"
        "Output ONLY clean spoken plain text ready for Deepgram Flux TTS (no markdown, no JSON wrapper, no bullet lists, no stage directions). "
        "The ONLY allowed inline markup is {pause:{duration_ms:N}} (500..3000 step 100) for natural beats.\n"
        f"{mode_rules}{instruction_block}{prev_block}"
    )

    contents: Any
    if use_vision and page_image_bytes is not None:
        mime = "image/png" if page_image_bytes[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
        contents = [
            prompt,
            types.Part.from_bytes(data=page_image_bytes, mime_type=mime),
        ]
    else:
        contents = f"{prompt}\n\nPAGE TEXT:\n{clean_raw}"

    text, model_used, attempts = await generate_with_fallback(
        api_key=api_key,
        contents=contents,
        preferred_text_model=preferred_text_model,
        page_number=page_number,
        dims=dims,
        jpeg_bytes=len(page_image_bytes) if page_image_bytes else 0,
        raw_text_len=len(clean_raw),
    )

    cleaned = re.sub(r"^```[a-z]*\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    upper = cleaned.upper()
    if upper in ("SKIP_PAGE", "[SKIP_PAGE]"):
        return "", "warm, clear, engaging audiobook narrator", "skipped", model_used, attempts
    if not cleaned or upper in ("NO_CONTENT", "[NO_CONTENT]", "NONE"):
        return "", "warm, clear, engaging audiobook narrator", "no_content", model_used, attempts
    return cleaned, "warm, clear, engaging audiobook narrator", "script_ready", model_used, attempts


def _extract_audio_bytes_from_interaction(interaction: Any) -> Optional[bytes]:
    output_audio = getattr(interaction, "output_audio", None)
    if output_audio is not None:
        data = getattr(output_audio, "data", None)
        if isinstance(data, bytes):
            return data
        if isinstance(data, str) and data:
            return base64.b64decode(data)
    outputs = getattr(interaction, "outputs", None) or []
    for item in outputs:
        item_type = getattr(item, "type", None)
        if item_type == "audio" or hasattr(item, "data"):
            data = getattr(item, "data", None)
            if isinstance(data, bytes):
                return data
            if isinstance(data, str) and data:
                return base64.b64decode(data)
    return None


def synthesize_gemini_tts(
    api_key: str,
    script: str,
    voice_id: str = "Kore",
    emotion_style: str = "warm, clear, engaging audiobook narrator",
    model: str = DEFAULT_TTS_MODEL,
) -> tuple[bytes, float]:
    """Synthesize expressive narration via Gemini 3.8 Flash TTS (v1beta interactions API)."""
    if not script.strip():
        raise HTTPException(status_code=400, detail="Cannot synthesize empty narration script.")
    selected_model = model if model in ALLOWED_TTS_MODELS else DEFAULT_TTS_MODEL
    selected_voice = voice_id.strip() or "Kore"
    style = emotion_style.strip() or "warm, clear, engaging audiobook narrator"
    try:
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        interaction = client.interactions.create(
            model=selected_model,
            input=[
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": script,
                            "annotations": [{"type": "speech_metadata", "style": style}],
                        }
                    ],
                }
            ],
            response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": selected_voice}]},
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini TTS synthesis failed: {exc}") from exc

    raw_audio = _extract_audio_bytes_from_interaction(interaction)
    if not raw_audio:
        raise HTTPException(status_code=502, detail="Gemini TTS returned no audio payload.")
    return ensure_wav_bytes(raw_audio)
