"""Local CPU voice synthesis via Kyutai Pocket TTS (~610 MB RAM) + curated voice bank."""

import gc
import importlib.util
import json
import os
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from app.core.config import settings
from app.services import dubbing_service


def _hf_home_for_models_dir(models_dir: Path) -> Path:
    sub = models_dir / "huggingface"
    return sub if sub.is_dir() else models_dir


def check_pocket_tts_availability() -> dict[str, Any]:
    """Check if pocket_tts is installed and HF weights or voice bank are cached locally."""
    models_dir = settings.effective_models_dir
    if importlib.util.find_spec("pocket_tts") is None:
        return {
            "available": False,
            "reason": "Local voice engine package is not installed",
            "setup_hint": "Install `pocket-tts` to enable local CPU voice synthesis.",
            "models_dir": str(models_dir),
        }

    hf_home = _hf_home_for_models_dir(models_dir)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["TORCH_HOME"] = str(models_dir)
    hf_hub_cache = hf_home / "hub"
    has_cached = any(hf_hub_cache.glob("*pocket-tts*")) if hf_hub_cache.is_dir() else False
    bank_manifest = models_dir / "voice_bank" / "voice_bank_manifest.json"
    has_bank = bank_manifest.is_file()
    has_hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if not has_cached and not has_bank and not has_hf_token:
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        has_hf_token = token_file.is_file()

    if not has_cached and not has_bank and not has_hf_token:
        return {
            "available": False,
            "reason": "Local voice weights are not cached yet",
            "setup_hint": f"Cache local voice weights under {models_dir}.",
            "models_dir": str(models_dir),
        }

    return {
        "available": True,
        "reason": "ready",
        "setup_hint": "",
        "models_dir": str(models_dir),
    }


def load_pocket_bank_actors() -> dict[str, Any]:
    models_dir = settings.effective_models_dir
    manifest_path = models_dir / "voice_bank" / "voice_bank_manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8")).get("actors") or {}
    except Exception:
        return {}


def assign_pocket_tts_voices(speaker_profiles: dict[str, dict[str, Any]]) -> dict[str, str]:
    """
    Assign each unique speaker 1-to-1 to a distinct gender- and pitch-matched Pocket TTS actor
    from voice_bank_manifest.json (never duplicating actors while distinct voices remain).
    """
    actors = load_pocket_bank_actors()
    ready = [a for a in actors.values() if a.get("cloned_kv_ready") and a.get("emotions")]
    if not ready:
        # Built-in catalog fallback if manifest file is absent
        fallback_male = ["catalog/jean", "catalog/stuart_bell", "catalog/marius", "catalog/rafael"]
        fallback_female = ["catalog/azelma", "catalog/estelle", "catalog/alba", "catalog/cosette"]
        used_fb: set[str] = set()
        out_fb: dict[str, str] = {}
        for lbl, prof in speaker_profiles.items():
            g = str(prof.get("inferred_gender") or "male").lower()
            pool = fallback_female if g == "female" else fallback_male
            cand = next((x for x in pool if x not in used_fb), pool[0])
            used_fb.add(cand)
            out_fb[lbl] = cand
            prof["voice_id"] = cand
        return out_fb

    used_ids: set[str] = set()
    assigned: dict[str, str] = {}
    for lbl, prof in speaker_profiles.items():
        gender = str(prof.get("inferred_gender") or "male").lower()
        target_f0 = float(prof.get("median_f0_hz") or (210.0 if gender == "female" else 130.0))
        avail = [a for a in ready if a["actor_id"] not in used_ids] or ready

        def _score(act: dict[str, Any]) -> tuple[int, float]:
            g_ok = 1 if str(act.get("gender", "")).lower() == gender else 0
            f0_dist = -abs(float(act.get("f0_hz") or 140.0) - target_f0)
            return (g_ok, f0_dist)

        chosen = max(avail, key=_score)
        aid = str(chosen["actor_id"])
        used_ids.add(aid)
        assigned[lbl] = aid
        prof["voice_id"] = aid
    return assigned


def _pick_bank_state_for_speaker(speaker_label: str, voice_hint: str, manifest_actors: dict[str, Any], used: dict[str, str]) -> Optional[str]:
    if voice_hint and voice_hint in manifest_actors:
        emos = manifest_actors[voice_hint].get("emotions") or {}
        if emos:
            return next(iter(emos.values()))
    if speaker_label in used:
        return used[speaker_label]
    ready = [a for a in manifest_actors.values() if a.get("cloned_kv_ready") and a.get("emotions")]
    if not ready:
        return None
    want_female = any(k in (voice_hint or "").lower() for k in ("female", "asteria", "luna", "stella", "athena", "hera", "kelsey", "azelma", "estelle"))
    taken = set(used.values())
    pool = [a for a in ready if next(iter(a["emotions"].values())) not in taken] or ready
    gender_pool = [a for a in pool if a.get("gender") == ("female" if want_female else "male")] or pool
    chosen = gender_pool[0]
    state_path = next(iter(chosen["emotions"].values()))
    used[speaker_label] = state_path
    return state_path


def synthesize_segments_pocket_tts(
    items: list[dict[str, Any]],
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> dict[str, Any]:
    """
    Sequentially synthesize segments on CPU using Pocket TTS + curated voice bank and unload afterward.
    Each item: {"text": str, "ref_wav": Optional[Path], "out_wav": Path, "speaker_label": str, "voice_id": str}
    """
    status = check_pocket_tts_availability()
    if not status["available"]:
        raise RuntimeError(f"Local voice engine unavailable: {status['reason']}. {status['setup_hint']}")

    models_dir = settings.effective_models_dir
    hf_home = _hf_home_for_models_dir(models_dir)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["TORCH_HOME"] = str(models_dir)

    manifest_path = models_dir / "voice_bank" / "voice_bank_manifest.json"
    manifest_actors: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest_actors = json.loads(manifest_path.read_text(encoding="utf-8")).get("actors") or {}
        except Exception:
            manifest_actors = {}

    from pocket_tts import TTSModel  # type: ignore

    tts_model = None
    voice_states: dict[str, Any] = {}
    speaker_to_state: dict[str, str] = {}
    try:
        tts_model = TTSModel.load_model()
        sr = int(getattr(tts_model, "sample_rate", 24000))
        total = len(items)
        for idx, item in enumerate(items):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Generation stopped by user.")
            text = str(item.get("text") or "").strip() or "..."
            out_wav: Path = Path(item["out_wav"])
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            spk_label = str(item.get("speaker_label") or f"Speaker {idx}")
            voice_hint = str(item.get("voice_id") or "")

            state_path = _pick_bank_state_for_speaker(spk_label, voice_hint, manifest_actors, speaker_to_state)
            if state_path and Path(state_path).is_file():
                if state_path not in voice_states:
                    voice_states[state_path] = tts_model.get_state_for_audio_prompt(state_path)
                vstate = voice_states[state_path]
            else:
                if "__default__" not in voice_states:
                    voice_states["__default__"] = tts_model.get_state_for_audio_prompt("alba")
                vstate = voice_states["__default__"]

            audio_tensor = tts_model.generate_audio(vstate, text)
            arr = audio_tensor.detach().cpu().numpy().astype(np.float32).reshape(-1)
            trimmed = dubbing_service._trim_tts_silence_42db(arr, sr, pad_ms=15)
            rms = float(np.sqrt(np.mean(np.square(trimmed))) + 1e-8) if trimmed.size else 1e-4
            cur_db = 20.0 * np.log10(rms)
            gain = 10.0 ** (max(-6.0, min(16.0, -18.0 - cur_db)) / 20.0)
            normed = np.clip(trimmed * gain, -0.95, 0.95)
            pcm16 = np.clip(normed * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(out_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())

            if on_progress is not None:
                on_progress(idx + 1, total)

        return {"engine": "local_pocket_tts", "count": total}
    finally:
        voice_states.clear()
        if tts_model is not None:
            del tts_model
        gc.collect()
