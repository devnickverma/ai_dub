"""Optional local CPU zero-shot voice cloning via Kyutai Pocket TTS (~610 MB RAM).

All weights are cached strictly inside settings.effective_models_dir (never C:).
If pocket-tts or Hugging Face gated weights are unavailable, falls back cleanly
without crashing so cloud_deepgram can handle synthesis.
"""

import gc
import importlib.util
import os
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.core.config import settings


def check_pocket_tts_availability() -> dict[str, Any]:
    """Check if pocket_tts is installed and HF weights are cached/accessible."""
    models_dir = settings.effective_models_dir
    if importlib.util.find_spec("pocket_tts") is None:
        return {
            "available": False,
            "reason": "pocket-tts package is not installed",
            "setup_hint": (
                "Install with `pip install pocket-tts`, accept gated model terms at "
                "https://huggingface.co/kyutai/pocket-tts, and run `huggingface-cli login`."
            ),
            "models_dir": str(models_dir),
        }

    # Verify cached HF snapshot or token without triggering an interactive prompt
    os.environ["HF_HOME"] = str(models_dir)
    os.environ["TORCH_HOME"] = str(models_dir)
    hf_hub_cache = models_dir / "hub"
    has_cached = any(hf_hub_cache.glob("*pocket-tts*")) if hf_hub_cache.is_dir() else False
    has_hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if not has_cached and not has_hf_token:
        # Check standard huggingface token file only as read-only existence check (never read contents)
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        has_hf_token = token_file.is_file()

    if not has_cached and not has_hf_token:
        return {
            "available": False,
            "reason": "Kyutai Pocket TTS weights are not cached locally and require one-time HF gated consent",
            "setup_hint": (
                "Accept terms at https://huggingface.co/kyutai/pocket-tts and run "
                "`huggingface-cli login` (or set HF_TOKEN) to download weights into "
                f"{models_dir}."
            ),
            "models_dir": str(models_dir),
        }

    return {
        "available": True,
        "reason": "ready",
        "setup_hint": "",
        "models_dir": str(models_dir),
    }


def synthesize_segments_pocket_tts(
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Sequentially synthesize segments on CPU using Pocket TTS and unload afterward.
    Each item: {"text": str, "ref_wav": Optional[Path], "out_wav": Path}
    """
    status = check_pocket_tts_availability()
    if not status["available"]:
        raise RuntimeError(f"Pocket TTS unavailable: {status['reason']}. {status['setup_hint']}")

    models_dir = settings.effective_models_dir
    os.environ["HF_HOME"] = str(models_dir)
    os.environ["TORCH_HOME"] = str(models_dir)

    from pocket_tts import TTSModel  # type: ignore

    tts_model = None
    voice_states: dict[str, Any] = {}
    try:
        tts_model = TTSModel.load_model()
        sr = int(getattr(tts_model, "sample_rate", 24000))
        for item in items:
            text = str(item.get("text") or "").strip() or "..."
            ref_wav: Optional[Path] = item.get("ref_wav")
            out_wav: Path = Path(item["out_wav"])
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            ref_key = str(ref_wav) if ref_wav and ref_wav.is_file() else "__default__"
            if ref_key not in voice_states:
                if ref_wav and ref_wav.is_file():
                    voice_states[ref_key] = tts_model.get_state_for_audio_prompt(str(ref_wav))
                else:
                    voice_states[ref_key] = tts_model.get_state_for_audio_prompt("alba")

            audio_tensor = tts_model.generate_audio(voice_states[ref_key], text)
            arr = audio_tensor.detach().cpu().numpy().astype(np.float32).reshape(-1)
            pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(out_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())
        return {"engine": "local_pocket_tts", "count": len(items)}
    finally:
        voice_states.clear()
        if tts_model is not None:
            del tts_model
        gc.collect()
