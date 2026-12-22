"""CPU-only smoke test for Kyutai Pocket TTS cached under D:\\ai_dub_models\\huggingface."""

import json
import os
import time
import wave
from pathlib import Path

os.environ["HF_HOME"] = r"D:\ai_dub_models\huggingface"
os.environ["TORCH_HOME"] = r"D:\ai_dub_models\torch_cache"

import numpy as np
from pocket_tts import TTSModel


def main() -> None:
    out_dir = Path(r"output\video_dubbing\pocket_tts_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load0 = time.perf_counter()
    model = TTSModel.load_model()
    load_sec = round(time.perf_counter() - t_load0, 2)
    sr = int(getattr(model, "sample_rate", 24000))
    print(f"[POCKET_SMOKE] loaded TTSModel on CPU in {load_sec}s | sample_rate={sr}", flush=True)

    samples = [
        ("alba", "And Yuno Grinberryall, who inherits that royal blood, awakens his Star Magic."),
        ("marius", "Leave the rest to me. Go find a recovery mage and get yourselves healed."),
    ]
    results = []
    for preset, text in samples:
        t0 = time.perf_counter()
        state = model.get_state_for_audio_prompt(preset)
        audio = model.generate_audio(state, text)
        wall_sec = round(time.perf_counter() - t0, 3)

        arr = audio.detach().cpu().numpy().astype(np.float32).reshape(-1)
        audio_sec = round(len(arr) / float(sr), 3)
        rms_db = round(20.0 * np.log10(float(np.sqrt(np.mean(arr * arr) + 1e-12)) + 1e-12), 2) if arr.size else -90.0
        rtf = round(wall_sec / max(0.01, audio_sec), 3)

        wav_path = out_dir / f"{preset}.wav"
        pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

        assert wav_path.is_file() and wav_path.stat().st_size > 1024
        assert rms_db > -50.0
        item = {
            "preset": preset,
            "wav_path": str(wav_path),
            "sample_rate": sr,
            "wall_sec": wall_sec,
            "audio_sec": audio_sec,
            "rtf": rtf,
            "rms_db": rms_db,
            "bytes": wav_path.stat().st_size,
        }
        results.append(item)
        print(f"[POCKET_SMOKE] {preset}: wall={wall_sec}s audio={audio_sec}s RTF={rtf}x rms={rms_db}dBFS sr={sr}", flush=True)

    (out_dir / "smoke_metrics.json").write_text(
        json.dumps({"load_sec": load_sec, "hf_home": os.environ["HF_HOME"], "samples": results}, indent=2),
        encoding="utf-8",
    )
    print("POCKET_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
