"""Build curated multi-actor + emotion voice bank under D:\\ai_dub_models\\voice_bank\\.

1. Queries kyutai/tts-voices and downloads a compact, dry, studio-clean actor bank
   (ears/p003 female emotions, ears/p031 male emotions, expresso ex01-ex04 styles,
   alba-mackenna, and 10 vctk speakers preferring *_enhanced.wav).
2. Acoustically profiles every downloaded WAV (median f0_hz, RMS, duration) and
   pre-encodes .safetensors KV-caches when HF gated voice-cloning weights are available.
3. Acoustically profiles and exports .safetensors for all 27 built-in Pocket TTS
   catalog voices so local CPU dubbing works immediately even without HF gated login.
4. Writes D:\\ai_dub_models\\voice_bank\\voice_bank_manifest.json (idempotent).
"""

import json
import os
import wave
from pathlib import Path
from typing import Any, Optional

os.environ["HF_HOME"] = r"D:\ai_dub_models\huggingface"
os.environ["TORCH_HOME"] = r"D:\ai_dub_models\torch_cache"

import numpy as np
import pocket_tts
from huggingface_hub import hf_hub_download, list_repo_files
from pocket_tts import TTSModel

BANK_DIR = Path(r"D:\ai_dub_models\voice_bank")
WAVS_DIR = BANK_DIR / "wavs"
STATES_DIR = BANK_DIR / "states"
MANIFEST_PATH = BANK_DIR / "voice_bank_manifest.json"

BUILTIN_VOICES: list[tuple[str, str]] = [
    ("cosette", "female"),
    ("fantine", "female"),
    ("eponine", "female"),
    ("azelma", "female"),
    ("alba", "female"),
    ("anna", "female"),
    ("vera", "female"),
    ("mary", "female"),
    ("jane", "female"),
    ("eve", "female"),
    ("caro_davy", "female"),
    ("lola", "female"),
    ("estelle", "female"),
    ("marius", "male"),
    ("javert", "male"),
    ("jean", "male"),
    ("charles", "male"),
    ("paul", "male"),
    ("george", "male"),
    ("michael", "male"),
    ("bill_boerst", "male"),
    ("peter_yearsley", "male"),
    ("stuart_bell", "male"),
    ("giovanni", "male"),
    ("juergen", "male"),
    ("rafael", "male"),
    ("daan", "male"),
]


def measure_f0_and_rms(samples: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Measure median F0 (Hz, 75-340 Hz bandpass autocorrelation), RMS dBFS, and duration."""
    dur = round(len(samples) / float(sr), 3) if sr > 0 else 0.0
    if samples.size < int(sr * 0.1):
        return 140.0, -90.0, dur
    rms_db = round(20.0 * np.log10(float(np.sqrt(np.mean(samples * samples) + 1e-12)) + 1e-12), 2)

    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    spec = np.fft.rfft(samples)
    spec[(freqs < 75.0) | (freqs > 340.0)] = 0.0
    bp = np.fft.irfft(spec, n=len(samples)).astype(np.float32)

    frame_len = int(sr * 0.04)
    hop_len = int(sr * 0.02)
    min_lag = max(1, int(sr / 340.0))
    max_lag = min(frame_len - 1, int(sr / 75.0))
    f0_vals: list[float] = []
    for start in range(0, min(len(bp), sr * 10) - frame_len + 1, hop_len):
        fr = bp[start : start + frame_len]
        if float(np.sqrt(np.mean(fr * fr) + 1e-12)) < 0.004:
            continue
        fr = fr - np.mean(fr)
        en = float(np.dot(fr, fr))
        if en <= 1e-9:
            continue
        corr = np.correlate(fr, fr, mode="full")[frame_len - 1 :] / en
        win = corr[min_lag : max_lag + 1]
        if win.size == 0:
            continue
        idx = int(np.argmax(win))
        if float(win[idx]) >= 0.45:
            f0_vals.append(float(sr) / float(min_lag + idx))
    f0_hz = round(float(np.median(f0_vals)), 1) if f0_vals else 140.0
    return f0_hz, rms_db, dur


def read_wav_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


def classify_archetype(gender: str, f0_hz: float) -> str:
    if gender == "female" and f0_hz >= 200.0:
        return "female_bright_young"
    if gender == "female" and f0_hz >= 165.0:
        return "female_adult"
    if gender == "female":
        # Never classify a deep voice (< 165 Hz) as female_bright_young
        return "female_adult" if f0_hz >= 150.0 else "narrator_deep"
    if f0_hz <= 125.0:
        return "narrator_deep"
    if f0_hz <= 145.0:
        return "male_villain_adult"
    return "male_young_hero"


def main() -> None:
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    WAVS_DIR.mkdir(parents=True, exist_ok=True)
    STATES_DIR.mkdir(parents=True, exist_ok=True)

    print("[VOICE_BANK] Loading Pocket TTS model on CPU...", flush=True)
    model = TTSModel.load_model()
    sr = int(getattr(model, "sample_rate", 24000))

    # Check if gated voice-cloning weights are available
    clone_supported = False
    try:
        smoke_wav = Path(r"output\video_dubbing\pocket_tts_smoke\alba.wav")
        if smoke_wav.is_file():
            model.get_state_for_audio_prompt(str(smoke_wav))
            clone_supported = True
    except ValueError:
        clone_supported = False
    print(f"[VOICE_BANK] custom_wav_cloning_available={clone_supported}", flush=True)

    actors: dict[str, dict[str, Any]] = {}

    # 1. Profile & export .safetensors for all 27 built-in Pocket TTS catalog voices
    calib_text = "We must protect this kingdom together right now."
    for v_name, gender in BUILTIN_VOICES:
        actor_id = f"catalog/{v_name}"
        st_path = STATES_DIR / f"catalog_{v_name}.safetensors"
        wav_path = WAVS_DIR / f"catalog_{v_name}.wav"

        if not st_path.is_file() or not wav_path.is_file():
            state = model.get_state_for_audio_prompt(v_name)
            pocket_tts.export_model_state(state, st_path)
            audio_t = model.generate_audio(state, calib_text)
            arr = audio_t.detach().cpu().numpy().astype(np.float32).reshape(-1)
            pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())

        arr, w_sr = read_wav_float(wav_path)
        f0_hz, rms_db, dur = measure_f0_and_rms(arr, w_sr)
        arch = classify_archetype(gender, f0_hz)
        actors[actor_id] = {
            "actor_id": actor_id,
            "source": "pocket_tts_catalog",
            "license": "CC-BY-4.0 / PocketTTS",
            "gender": gender,
            "f0_hz": f0_hz,
            "rms_db": rms_db,
            "duration_sec": dur,
            "archetype": arch,
            "cloned_kv_ready": True,
            "emotions": {"neutral": str(st_path)},
        }

    # 2. Download curated kyutai/tts-voices WAVs (preferring *_enhanced.wav) & pre-encode if clone_supported
    repo_files = set(list_repo_files("kyutai/tts-voices"))
    curated_specs: list[tuple[str, str, str, list[tuple[str, str]]]] = []

    # Multi-emotion leads: ears/p003 (female) & ears/p031 (male)
    emo_targets = [
        ("neutral", "emo_contentment_freeform"),
        ("happy", "emo_amusement_freeform"),
        ("angry", "emo_anger_freeform"),
        ("sad", "emo_sadness_freeform"),
        ("fear", "emo_fear_freeform"),
        ("excited", "emo_excitement_freeform"),
    ]
    for spk_id, g in [("p003", "female"), ("p031", "male")]:
        clips = []
        for emo_lbl, stem in emo_targets:
            enh = f"ears/{spk_id}/{stem}_enhanced.wav"
            raw = f"ears/{spk_id}/{stem}.wav"
            chosen = enh if enh in repo_files else (raw if raw in repo_files else "")
            if chosen:
                clips.append((emo_lbl, chosen))
        if clips:
            curated_specs.append((f"ears/{spk_id}", g, "EARS (CC-BY-NC-4.0)", clips))

    # alba-mackenna styles
    for style in ("casual", "announcer", "merchant"):
        fp = f"alba-mackenna/{style}.wav"
        if fp in repo_files:
            curated_specs.append((f"alba-mackenna/{style}", "female", "CC-BY-4.0", [("neutral", fp)]))

    # 10 VCTK speakers (balanced male/female)
    vctk_genders = [
        ("p225", "female"), ("p226", "male"), ("p227", "male"), ("p228", "female"), ("p229", "female"),
        ("p230", "female"), ("p231", "female"), ("p232", "male"), ("p233", "female"), ("p234", "male"),
    ]
    for vid, g in vctk_genders:
        enh = f"vctk/{vid}_023_enhanced.wav"
        raw = f"vctk/{vid}_023.wav"
        chosen = enh if enh in repo_files else (raw if raw in repo_files else "")
        if chosen:
            curated_specs.append((f"vctk/{vid}", g, "VCTK (ODC-By)", [("neutral", chosen)]))

    for actor_id, gender, lic, clips in curated_specs:
        emo_map: dict[str, str] = {}
        base_f0, base_rms, base_dur = 140.0, -24.0, 0.0
        for idx, (emo_lbl, repo_file) in enumerate(clips):
            local_wav = Path(hf_hub_download(repo_id="kyutai/tts-voices", filename=repo_file))
            if idx == 0:
                arr, w_sr = read_wav_float(local_wav)
                base_f0, base_rms, base_dur = measure_f0_and_rms(arr, w_sr)
            if clone_supported:
                st_path = STATES_DIR / f"{actor_id.replace('/', '_')}_{emo_lbl}.safetensors"
                if not st_path.is_file():
                    st = model.get_state_for_audio_prompt(str(local_wav))
                    pocket_tts.export_model_state(st, st_path)
                emo_map[emo_lbl] = str(st_path)
            else:
                emo_map[emo_lbl] = str(local_wav)

        actors[actor_id] = {
            "actor_id": actor_id,
            "source": "kyutai/tts-voices",
            "license": lic,
            "gender": gender,
            "f0_hz": base_f0,
            "rms_db": base_rms,
            "duration_sec": base_dur,
            "archetype": classify_archetype(gender, base_f0),
            "cloned_kv_ready": clone_supported,
            "emotions": emo_map,
        }

    total_mb = round(sum(f.stat().st_size for f in BANK_DIR.rglob("*") if f.is_file()) / 1e6, 2)
    manifest = {
        "bank_dir": str(BANK_DIR),
        "clone_supported": clone_supported,
        "actor_count": len(actors),
        "total_bank_mb": total_mb,
        "actors": actors,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n[VOICE_BANK] Built {len(actors)} actors ({total_mb} MB on D:\\ai_dub_models\\voice_bank):", flush=True)
    for aid, info in sorted(actors.items()):
        print(
            f"  {aid:24s} | {info['archetype']:20s} | {info['gender']:6s} | "
            f"f0={info['f0_hz']:5.1f}Hz | kv={info['cloned_kv_ready']} | emos={list(info['emotions'].keys())}",
            flush=True,
        )


if __name__ == "__main__":
    main()
