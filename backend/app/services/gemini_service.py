"""Quota-aware async Gemini/Gemma script & vision reader with per-model cooldowns and WAV utilities."""

import asyncio
import base64
import hashlib
import io
import re
import struct
import time
import wave
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from fastapi import HTTPException
from google import genai
from google.genai import types

SCRIPT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
ALLOWED_TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")

NarrationMode = Literal["auto", "exact", "clean", "manga"]

DOC_TYPE_CHOICES = (
    "manga_comic",
    "fiction_storybook",
    "educational_textbook",
    "notes_study",
    "research_report",
    "business_slides",
    "qa_worksheet",
    "exact_verbatim",
    "mixed_other",
)

DOC_TYPE_PRESETS: dict[str, dict[str, Any]] = {
    "manga_comic": {
        "tone": "dramatic_cinematic",
        "reading_order": "rtl",
        "suggested_expressivity": 1,
        "narration_rules": "Weave visual action, facial expressions, mood/SFX, and dialogue naturally; skip copyright/ISBN boilerplate.",
    },
    "fiction_storybook": {
        "tone": "warm_storytelling",
        "reading_order": "ltr",
        "suggested_expressivity": 1,
        "narration_rules": "Warm immersive audiobook cadence with natural dialogue and scene-setting; skip legal/copyright pages.",
    },
    "educational_textbook": {
        "tone": "informative_engaging",
        "reading_order": "ltr",
        "suggested_expressivity": 0,
        "narration_rules": "Clear teacher tone; explain diagrams and flowcharts visually; speak math formulas in plain English.",
    },
    "notes_study": {
        "tone": "concise_study",
        "reading_order": "ltr",
        "suggested_expressivity": 0,
        "narration_rules": "Turn bullet fragments, arrows, and handwritten scans into clean flowing study recaps without guessing illegible words.",
    },
    "research_report": {
        "tone": "analytical_clear",
        "reading_order": "ltr",
        "suggested_expressivity": 0,
        "narration_rules": "Lead with key takeaways; interpret charts and tables into spoken insights; skip DOI/copyright and pure reference dumps.",
    },
    "business_slides": {
        "tone": "presenter_crisp",
        "reading_order": "ltr",
        "suggested_expressivity": 0,
        "narration_rules": "Connect slide titles, bullets, and charts into cohesive presenter narration without saying 'Bullet one'.",
    },
    "qa_worksheet": {
        "tone": "quiz_interactive",
        "reading_order": "ltr",
        "suggested_expressivity": 0,
        "narration_rules": "Read each question clearly, insert a {pause:{duration_ms:1000}} thinking pause, then state the answer calmly.",
    },
    "exact_verbatim": {
        "tone": "neutral_verbatim",
        "reading_order": "ltr",
        "suggested_expressivity": 0,
        "narration_rules": "Faithful word-for-word reading fixing only broken line-wrap hyphens; no filler or extra visual commentary.",
    },
    "mixed_other": {
        "tone": "warm_clear",
        "reading_order": "ltr",
        "suggested_expressivity": 0,
        "narration_rules": "Adapt smoothly per page to text, tables, or visual diagrams; skip pure boilerplate.",
    },
}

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

    is_daily = any(tok in msg for tok in ("per day", "daily", "rpd", "requests_per_day"))
    if status_code == 429 or re.search(r"\b429\b", msg) or "resource_exhausted" in msg or "quota" in msg:
        return "recoverable", 600.0 if is_daily else 60.0

    if status_code in (404, 503, 504) or any(
        tok in msg
        for tok in ("503", "504", "404", "unavailable", "overloaded", "timeout", "timed out", "not_found", "unsupported", "deadline_exceeded")
    ):
        return "recoverable", 30.0

    if status_code in (401, 403) or re.search(r"\b(401|403)\b", msg) or any(
        tok in msg for tok in ("api_key_invalid", "invalid api key", "permission_denied", "permission denied")
    ):
        return "auth", 0.0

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


def _safe_int_expressivity(val: Any, default: int = 0) -> int:
    try:
        return max(-2, min(2, int(str(val).strip())))
    except Exception:
        return default


def parse_doc_profile_response(
    raw_text: str,
    sample_pages: list[int],
    doc_title: str = "",
) -> dict[str, Any]:
    """Parse plain key/value profile tags without relying on hanging JSON schemas."""
    fields: dict[str, str] = {}
    for line in (raw_text or "").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = re.sub(r"[^A-Z0-9_]", "", k.strip().upper())
        if key:
            fields[key] = v.strip()

    doc_type = fields.get("DOC_TYPE", "mixed_other").strip().lower()
    if doc_type not in DOC_TYPE_CHOICES:
        doc_type = "mixed_other"

    preset = DOC_TYPE_PRESETS[doc_type]
    tone = fields.get("TONE", "").strip() or preset["tone"]
    reading_order = fields.get("READING_ORDER", "").strip().lower()
    if reading_order not in ("rtl", "ltr"):
        reading_order = preset["reading_order"]

    suggested_expr = _safe_int_expressivity(
        fields.get("SUGGESTED_EXPRESSIVITY"), preset["suggested_expressivity"]
    )
    lang = (fields.get("LANGUAGE_HINT", "en").strip().lower() or "en")[:16]
    names = fields.get("KNOWN_NAMES", "").strip()
    if names.upper() in ("NONE", "N/A", "-"):
        names = ""
    summary = fields.get("DOCUMENT_SUMMARY", "").strip() or (
        f"Document titled '{doc_title}'." if doc_title else "Uploaded PDF document."
    )
    rules = fields.get("NARRATION_RULES", "").strip() or preset["narration_rules"]

    return {
        "doc_type": doc_type,
        "tone": tone,
        "reading_order": reading_order,
        "suggested_expressivity": suggested_expr,
        "language_hint": lang,
        "known_names": names,
        "document_summary": summary,
        "narration_rules": rules,
        "sample_pages": sample_pages,
        "source": "auto_ai",
        "detected_at": datetime.now(timezone.utc).isoformat(),
    }


def build_heuristic_profile(
    samples: list[dict[str, Any]],
    doc_title: str = "",
    requested_doc_type: str = "auto",
    custom_brief: Optional[str] = None,
) -> dict[str, Any]:
    """Deterministic fallback profile when AI profiling is skipped, manual, or unavailable."""
    sample_pages = [int(s["page_number"]) for s in samples] if samples else [1]
    if requested_doc_type == "other_custom":
        return {
            "doc_type": "other_custom",
            "tone": "custom_brief",
            "reading_order": "ltr",
            "suggested_expressivity": 1,
            "language_hint": "en",
            "known_names": "",
            "document_summary": (custom_brief or "").strip() or f"Custom narration for '{doc_title}'.",
            "narration_rules": (custom_brief or "").strip(),
            "sample_pages": sample_pages,
            "source": "custom",
            "detected_at": datetime.now(timezone.utc).isoformat(),
        }

    if requested_doc_type in DOC_TYPE_PRESETS:
        preset = DOC_TYPE_PRESETS[requested_doc_type]
        return {
            "doc_type": requested_doc_type,
            "tone": preset["tone"],
            "reading_order": preset["reading_order"],
            "suggested_expressivity": preset["suggested_expressivity"],
            "language_hint": "en",
            "known_names": "",
            "document_summary": f"{requested_doc_type.replace('_', ' ').title()} document '{doc_title}'.".strip(),
            "narration_rules": preset["narration_rules"],
            "sample_pages": sample_pages,
            "source": "manual",
            "detected_at": datetime.now(timezone.utc).isoformat(),
        }

    avg_text_len = (
        sum(int(s.get("raw_len", 0)) for s in samples) / max(1, len(samples))
        if samples
        else 0.0
    )
    combined_text = " ".join((s.get("raw_text") or "").lower() for s in samples)

    if avg_text_len < 40:
        inferred = "manga_comic"
    elif "question" in combined_text and "answer" in combined_text:
        inferred = "qa_worksheet"
    elif any(k in combined_text for k in ("abstract", "methodology", "references", "et al")):
        inferred = "research_report"
    elif any(k in combined_text for k in ("chapter", "exercise", "definition", "theorem")):
        inferred = "educational_textbook"
    else:
        inferred = "mixed_other"

    preset = DOC_TYPE_PRESETS[inferred]
    return {
        "doc_type": inferred,
        "tone": preset["tone"],
        "reading_order": preset["reading_order"],
        "suggested_expressivity": preset["suggested_expressivity"],
        "language_hint": "en",
        "known_names": "",
        "document_summary": f"Heuristic profile for '{doc_title or 'PDF document'}'.",
        "narration_rules": preset["narration_rules"],
        "sample_pages": sample_pages,
        "source": "heuristic_fallback",
        "detected_at": datetime.now(timezone.utc).isoformat(),
    }


async def profile_document(
    api_key: str,
    samples: list[dict[str, Any]],
    doc_title: str = "",
    requested_doc_type: str = "auto",
    custom_brief: Optional[str] = None,
) -> dict[str, Any]:
    """Stage 0: Fast multi-page document profiler with heuristic fallback."""
    t0 = time.perf_counter()
    sample_pages = [int(s["page_number"]) for s in samples] if samples else [1]

    if requested_doc_type != "auto":
        profile = build_heuristic_profile(samples, doc_title, requested_doc_type, custom_brief)
        print(
            f"[DOC_PROFILE] source={profile['source']} doc_type={profile['doc_type']} tone={profile['tone']} "
            f"reading_order={profile['reading_order']} language_hint={profile['language_hint']} "
            f"sample_pages={sample_pages} elapsed_ms={int((time.perf_counter() - t0) * 1000)} model_used=none",
            flush=True,
        )
        return profile

    prompt_lines = [
        "Analyze these sampled pages from a PDF document and output ONLY plain key: value lines (NO JSON, NO markdown).",
        f"Title: {doc_title or 'Unknown'}",
        f"Allowed DOC_TYPE values: {' | '.join(DOC_TYPE_CHOICES)}",
        "Output exact keys:",
        "DOC_TYPE: <one of allowed values>",
        "TONE: <short snake_case tone>",
        "READING_ORDER: <rtl for Japanese manga, otherwise ltr>",
        "SUGGESTED_EXPRESSIVITY: <0 for manga_comic/fiction_storybook/business_slides, -1 for educational_textbook/research_report/notes_study/qa_worksheet, range -2 to 2>",
        "LANGUAGE_HINT: <ISO code like en, ja, hi, es, or mixed>",
        "KNOWN_NAMES: <comma-separated character/author names explicitly printed on pages or title, or NONE>",
        "DOCUMENT_SUMMARY: <1-2 sentences>",
        "NARRATION_RULES: <1-2 sentences on style, visuals to explain, and boilerplate to skip>",
        "Note: If any sampled page clearly contains numbered problems, quiz questions, exercises, or answer keys, set DOC_TYPE: qa_worksheet.",
        "",
    ]
    contents: list[Any] = ["\n".join(prompt_lines)]
    for s in samples:
        pno = s["page_number"]
        raw = (s.get("raw_text") or "").strip()
        contents.append(f"--- Sample Page {pno} (text_len={s.get('raw_len', 0)}) ---\n{raw or '[Image/Scan Page]'}")
        thumb = s.get("thumb_jpeg")
        if thumb:
            contents.append(types.Part.from_bytes(data=thumb, mime_type="image/jpeg"))

    try:
        raw_resp, model_used, _ = await generate_with_fallback(
            api_key=api_key,
            contents=contents,
            page_number=sample_pages[0],
            dims="profile",
            raw_text_len=sum(int(s.get("raw_len", 0)) for s in samples),
        )
        profile = parse_doc_profile_response(raw_resp, sample_pages, doc_title=doc_title)
        profile["model_used"] = model_used
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        print(
            f"[DOC_PROFILE] source={profile['source']} doc_type={profile['doc_type']} tone={profile['tone']} "
            f"reading_order={profile['reading_order']} language_hint={profile['language_hint']} "
            f"sample_pages={sample_pages} elapsed_ms={elapsed_ms} model_used={model_used}",
            flush=True,
        )
        return profile
    except HTTPException as exc:
        if exc.status_code == 401:
            raise
    except Exception:
        pass

    profile = build_heuristic_profile(samples, doc_title, "auto", custom_brief)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    print(
        f"[DOC_PROFILE] source={profile['source']} doc_type={profile['doc_type']} tone={profile['tone']} "
        f"reading_order={profile['reading_order']} language_hint={profile['language_hint']} "
        f"sample_pages={sample_pages} elapsed_ms={elapsed_ms} model_used=fallback",
        flush=True,
    )
    return profile


def _resolve_effective_doc_type(
    mode: str,
    doc_profile: Optional[dict[str, Any]],
    custom_brief: Optional[str],
) -> str:
    if custom_brief and custom_brief.strip() and (doc_profile or {}).get("doc_type") == "other_custom":
        return "other_custom"
    if doc_profile and doc_profile.get("doc_type") in (*DOC_TYPE_CHOICES, "other_custom"):
        return str(doc_profile["doc_type"])
    if mode == "exact":
        return "exact_verbatim"
    if mode == "manga":
        return "manga_comic"
    if mode == "clean":
        return "mixed_other"
    return "mixed_other"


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
    doc_profile: Optional[dict[str, Any]] = None,
    custom_brief: Optional[str] = None,
    is_double_spread: bool = False,
    detail_level: Literal["concise", "moderate", "descriptive"] = "moderate",
    allow_auto_skip: bool = False,
) -> tuple[str, str, str, str, list[dict[str, str]]]:
    """
    Universal prompt engine for all document types via quota-aware async Gemini/Gemma fallback chain.
    Returns (narration_script, emotion_style, status, model_used, fallback_attempts).
    """
    clean_raw = (raw_text or "").strip()
    eff_type = _resolve_effective_doc_type(
        content_type if content_type in ("manga", "notes", "report", "exact") else mode,
        doc_profile,
        custom_brief,
    )
    # If auto without profile and image-based page, treat as manga_comic/visual scan
    if doc_profile is None and mode == "auto" and len(clean_raw) < 25 and page_image_bytes is not None:
        eff_type = "manga_comic"

    use_vision = page_image_bytes is not None and (
        eff_type in ("manga_comic", "business_slides", "other_custom")
        or len(clean_raw) < 25
        or eff_type in ("educational_textbook", "research_report", "notes_study")
    )
    # For text-heavy non-visual pages (>250 chars) in clean/exact/qa modes, text-only is faster unless sparse
    if eff_type == "exact_verbatim" and len(clean_raw) >= 25:
        use_vision = False

    if not use_vision and not clean_raw:
        return "", "warm, clear, engaging audiobook narrator", "no_content", "none", []

    has_user_instruction = bool(user_instruction and user_instruction.strip())
    prof = doc_profile or {}
    reading_order = str(prof.get("reading_order", "rtl" if eff_type == "manga_comic" else "ltr"))
    order_desc = "right-to-left, top-to-bottom" if reading_order == "rtl" else "left-to-right, top-to-bottom"
    known_names = str(prof.get("known_names", "")).strip()
    doc_summary = str(prof.get("document_summary", "")).strip()
    lang_hint = str(prof.get("language_hint", "en")).strip().lower()

    title_ctx = f"Document: '{doc_title.strip()}'. " if doc_title and doc_title.strip() else ""
    summary_ctx = f"Summary: {doc_summary} " if doc_summary else ""
    names_ctx = (
        f"Known grounded names: {known_names}. "
        if known_names
        else "No specific character names are established yet. "
    )
    spread_ctx = (
        f"NOTE: This is a WIDE DOUBLE-PAGE SPREAD — read across both halves in {order_desc} order without skipping either side. "
        if is_double_spread
        else ""
    )
    lang_ctx = (
        f"LANGUAGE RULE: Source text/art includes '{lang_hint}'. Deepgram Flux TTS is English-only, so output natural spoken ENGLISH narration (preserving proper nouns cleanly). "
        if lang_hint and not lang_hint.startswith("en")
        else ""
    )
    non_exact_cleanup = (
        "Never drone raw URLs, hex hashes, Markdown pipes, or raw code syntax—summarize them naturally ('the link shown on screen', or concise plain-English purpose). "
        "Never say 'final page of the book' or 'as we wrap up the book'—narrate each page naturally within the selected range. "
        if eff_type != "exact_verbatim"
        else ""
    )
    detail_map = {
        "concise": "DETAIL LEVEL — CONCISE (~25-60 words): Cover ONLY the key moments or main points. Skip minor background details.",
        "moderate": "DETAIL LEVEL — MODERATE (~60-120 words): Balanced, natural pacing covering the core story or concepts without dragging.",
        "descriptive": "DETAIL LEVEL — DESCRIPTIVE (~120-210 words): Richer explanation preserving full context, visual details, dialogue, and technical takeaways.",
    }
    detail_ctx = (
        f"{detail_map.get(detail_level, detail_map['moderate'])}\n"
        "VOICE & FLOW: Write like a calm, natural human narrator speaking out loud—use natural contractions ('it's', 'we're', 'don't', 'that's') and varied sentence length. "
        "NEVER start pages with repetitive filler openers ('Now,', 'You know,', 'Look closely here,', 'Now, stepping into...'). Jump straight into the scene or concept. "
        "Insert 1-3 {pause:{duration_ms:N}} markers MAX per page, placed ONLY at major sentence or scene transitions (never mid-sentence or right after a comma).\n"
        if eff_type != "exact_verbatim"
        else ""
    )
    grounding_rule = (
        "- STRICT VISUAL GROUNDING: NEVER assume or invent character names OR relationships ('little brother', 'sister', 'siblings', 'mother', 'father') "
        "unless EXPLICITLY stated in the text/speech bubbles on THIS page or in Known grounded names! "
        "If people appear without confirmed names or relationships, describe them strictly as visible (e.g., \"two figures down by the house—one smiles and calls out, 'Oh, Tanjiro!'\" instead of \"his younger siblings\").\n"
    )
    if has_user_instruction:
        skip_rule = "If the user instruction asks to skip unnecessary info and move on, output a brief 1-line natural bridge instead of SKIP_PAGE."
    elif allow_auto_skip:
        skip_rule = "If this page is purely copyright/legal fine print, publisher addresses, ISBN/barcode, blank art, or pure title/credit/bibliography dump, reply with exactly: SKIP_PAGE"
    else:
        skip_rule = "NEVER reply SKIP_PAGE. Narrate every page cleanly—including abstracts, tables, charts, diagrams, conclusions, and references—using the visible text or visual layout."

    if eff_type == "manga_comic":
        cover_rule = (
            "Page 1 (Cover/Title Page): give an energetic 1-2 sentence hook (<= 60 words). "
            if page_number == 1 and not has_user_instruction
            else ""
        )
        mode_rules = (
            f"STYLE: CINEMATIC MANGA / COMIC STORYTELLER (follow {order_desc} reading flow silently).\n"
            "- NEVER mention page/panel layout or reading direction (FORBIDDEN phrases: 'moving right to left', 'in the middle tier', 'down in the final panels', 'top panel', 'bottom panel', 'on the left/right side of the page'). Tell the story seamlessly as if watching an animated scene.\n"
            "- Weave ALL FOUR layers naturally into flowing narration (never dryly list them):\n"
            "  1) Visual action (movement, posture, framing, body language)\n"
            "  2) Emotion & expressions (wide eyes, trembling hands, clenched jaw, tears, shock, determination)\n"
            "  3) Setting, mood & SFX (weather, shadows, impact lines, dramatic sound effects)\n"
            "  4) Role-tagged dialogue & inner thought: explicitly separate narrator framing from character speech or thought (e.g., \"Narrator: ...\", \"Tanjiro thinks: ...\", \"Tanjiro says: ...\", or natural \"Tanjiro thinks, ...\"), and insert a {pause:{duration_ms:700}} beat between major dialogue or scene transitions.\n"
            f"{grounding_rule}"
            f"- {cover_rule}For author notes/TOC/bonus sketch pages: 1 crisp sentence max.\n"
            f"- {skip_rule}\n"
            "- If zero readable text/dialogue and no meaningful story action, reply with exactly: NO_CONTENT"
        )
    elif eff_type == "fiction_storybook":
        mode_rules = (
            "STYLE: WARM STORYBOOK / NOVEL NARRATOR.\n"
            "- Warm, immersive audiobook tone with natural dialogue cadence, light scene-setting for any illustrations, and 1-3 {pause:{duration_ms:N}} beats.\n"
            f"{grounding_rule}"
            f"- {skip_rule}"
        )
    elif eff_type == "educational_textbook":
        mode_rules = (
            "STYLE: CLEAR EDUCATIONAL TEACHER (~80-190 words).\n"
            "- Explain concepts smoothly without dramatic filler slang.\n"
            "- Visually describe diagrams, flowcharts, and labeled figures clearly.\n"
            "- Read math formulas and equations in spoken plain English (never raw LaTeX/symbol strings).\n"
            f"- Strip running headers/footers/page numbers. {skip_rule}"
        )
    elif eff_type == "notes_study":
        mode_rules = (
            "STYLE: CONCISE STUDY RECAP (~60-160 words).\n"
            "- Turn bullet fragments, arrows ('->'), and shorthand into clean flowing sentences.\n"
            "- For handwritten scans, read via vision accurately without guessing illegible words (note briefly if unclear).\n"
            f"- Skip page margins/doodles. {skip_rule}"
        )
    elif eff_type == "research_report":
        mode_rules = (
            "STYLE: ANALYTICAL RESEARCH NARRATOR (~80-180 words).\n"
            "- Lead with the key takeaway, summarize statistics/findings cleanly, and interpret charts/graphs/tables into spoken insights (never drone cell-by-cell).\n"
            f"- Skip repetitive headers, footers, DOI/copyright boilerplate, and pure reference lists. {skip_rule}"
        )
    elif eff_type == "business_slides":
        mode_rules = (
            "STYLE: CRISP PRESENTER (~60-150 words).\n"
            "- Connect the slide title, key points, and charts/diagrams into cohesive spoken presentation flow (never say 'Bullet one... Bullet two...').\n"
            f"- {skip_rule}"
        )
    elif eff_type == "qa_worksheet":
        mode_rules = (
            "STYLE: Q&A / QUIZ INSTRUCTOR (~60-180 words).\n"
            "- Read each question clearly, insert a thinking pause {pause:{duration_ms:1000}} when an answer follows, then read the answer calmly without spoiling it beforehand.\n"
            f"- {skip_rule}"
        )
    elif eff_type == "exact_verbatim":
        mode_rules = (
            "STYLE: EXACT VERBATIM.\n"
            "- Read faithfully word-for-word, fixing only broken line-wrap hyphens.\n"
            "- NO filler words, NO paraphrasing, NO extra visual commentary, NO pauses.\n"
            "- Do NOT skip unless the page is completely blank (reply SKIP_PAGE only if completely blank)."
        )
    elif eff_type == "other_custom":
        brief = (custom_brief or prof.get("narration_rules") or "").strip()
        mode_rules = (
            f"STYLE: CUSTOM USER BRIEF (TOP PRIORITY): {brief}\n"
            "- Ground names strictly in visible text/Known grounded names. Use 1-3 {pause:{duration_ms:N}} markers only where natural.\n"
            "- Reply SKIP_PAGE only if blank or explicitly requested by the custom brief."
        )
    else:  # mixed_other
        mode_rules = (
            "STYLE: ADAPTIVE AUDIOBOOK NARRATOR (~80-180 words).\n"
            "- Adapt smoothly to text, tables, or visual diagrams on this page; strip headers/footers/page numbers.\n"
            f"- {skip_rule}"
        )

    instruction_block = (
        f"\nUSER EDIT INSTRUCTION (HIGHEST PRIORITY): {user_instruction.strip()}"
        if has_user_instruction
        else ""
    )
    prev_block = (
        f"\nPREVIOUS SCRIPT CONTEXT: {previous_script.strip()}"
        if previous_script and previous_script.strip() and has_user_instruction
        else ""
    )

    prompt = (
        f"Context: {title_ctx}Page {page_number} of {max(1, total_pages)}. {summary_ctx}{names_ctx}{spread_ctx}\n"
        f"{lang_ctx}{non_exact_cleanup}{detail_ctx}"
        "Output ONLY clean spoken plain text ready for Deepgram Flux TTS (no markdown, no JSON wrapper, no bullet lists, no stage directions). "
        "The ONLY allowed inline markup is {pause:{duration_ms:N}} (500..3000 step 100).\n"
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
        if allow_auto_skip or has_user_instruction:
            return "", "warm, clear, engaging audiobook narrator", "skipped", model_used, attempts
        fallback_txt = clean_raw[:600] if clean_raw else "This page presents visual figures or reference details."
        return fallback_txt, "warm, clear, engaging audiobook narrator", "script_ready", model_used, attempts
    if not cleaned or upper in ("NO_CONTENT", "[NO_CONTENT]", "NONE"):
        if not allow_auto_skip and clean_raw:
            return clean_raw[:600], "warm, clear, engaging audiobook narrator", "script_ready", model_used, attempts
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
