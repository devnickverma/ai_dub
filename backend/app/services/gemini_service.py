"""Gemini 3.5 Flash-Lite script cleanup and Gemini 3.8 Flash TTS synthesis."""

import base64
import io
import json
import re
import wave
from typing import Any, Optional

from fastapi import HTTPException
from google import genai
from google.genai import types

SCRIPT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
ALLOWED_TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")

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


def _wrap_pcm_as_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1, sample_width: int = 2) -> bytes:
    """Wrap raw 16-bit signed little-endian PCM bytes in a RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def compute_wav_duration(wav_bytes: bytes) -> float:
    """Compute exact WAV duration in seconds."""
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
    """Ensure audio bytes have a valid RIFF WAV header and return (wav_bytes, duration_sec)."""
    if raw_audio[:4] == b"RIFF":
        wav_bytes = raw_audio
    else:
        wav_bytes = _wrap_pcm_as_wav(raw_audio)
    return wav_bytes, compute_wav_duration(wav_bytes)


def clean_page_for_narration(
    api_key: str,
    raw_text: str,
    emotional_cues: bool = True,
    tone_hint: Optional[str] = None,
) -> tuple[str, str]:
    """Rewrite raw extracted PDF text into a listenable narration script using Gemini 3.5 Flash-Lite."""
    if not raw_text.strip():
        return "", "warm, clear, engaging audiobook narrator"

    cue_instruction = (
        "Insert tasteful, sparse inline vocal/pacing cues in angle brackets such as <short pause> "
        "only where natural breathing or dramatic beats help listening."
        if emotional_cues
        else "Do NOT insert any angle-bracket cues or stage directions."
    )
    tone_line = f"Requested tone/style hint: {tone_hint.strip()}" if tone_hint and tone_hint.strip() else ""

    prompt = (
        "You are an expert audiobook adapter. Rewrite the following raw PDF page text into a smooth, "
        "natural spoken narration script.\n"
        "- Remove stray running headers, footers, isolated page numbers, broken hyphenated line-wraps, "
        "and markdown/table formatting clutter.\n"
        "- Expand abbreviations or symbols cleanly for listening (e.g. '&' -> 'and', '%' -> 'percent').\n"
        "- Preserve all factual meaning and flow without summarizing away content.\n"
        f"- {cue_instruction}\n"
        f"{tone_line}\n\n"
        "Return strict JSON with exactly two keys:\n"
        '  "narration_script": string,\n'
        '  "emotion_style": short acting direction string (e.g. "warm, clear, engaging audiobook narrator")\n\n'
        f"RAW PAGE TEXT:\n{raw_text}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=SCRIPT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        text = (response.text or "").strip()
        # Strip accidental markdown fences if present
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        data = json.loads(text)
        script = str(data.get("narration_script", "")).strip() or raw_text.strip()
        style = str(data.get("emotion_style", "")).strip() or "warm, clear, engaging audiobook narrator"
        return script, style
    except json.JSONDecodeError:
        cleaned = (response.text or "").strip() if "response" in locals() else raw_text.strip()
        return cleaned or raw_text.strip(), "warm, clear, engaging audiobook narrator"
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini script preparation failed: {exc}") from exc


def _extract_audio_bytes_from_interaction(interaction: Any) -> Optional[bytes]:
    """Extract base64 or raw audio bytes from Gemini Interaction response."""
    output_audio = getattr(interaction, "output_audio", None)
    if output_audio is not None:
        data = getattr(output_audio, "data", None)
        if isinstance(data, bytes):
            return data
        if isinstance(data, str) and data:
            return base64.b64decode(data)

    # Fallback: check outputs list if SDK returns audio blocks in interaction.outputs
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
                            "annotations": [
                                {
                                    "type": "speech_metadata",
                                    "style": style,
                                }
                            ],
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
