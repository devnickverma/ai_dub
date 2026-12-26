"""Milestone 1: Zero-Bleed Local CPU Stem Separation (audio-separator + ONNX) with strict memory cleanup."""

import gc
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from fastapi import HTTPException

from app.core.config import settings

DEFAULT_SEPARATION_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"


def _get_ffmpeg_bin() -> str:
    bin_path = shutil.which("ffmpeg")
    if not bin_path:
        raise HTTPException(status_code=500, detail="FFmpeg is not installed on PATH.")
    return bin_path


def extract_44k_stereo_audio(video_path: Path, wav_out: Path) -> None:
    """Extract full-quality 44.1 kHz stereo PCM WAV for stem separation & speaker cloning."""
    ffmpeg_bin = _get_ffmpeg_bin()
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            str(wav_out),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0 or not wav_out.is_file():
        err = res.stderr.decode("utf-8", errors="ignore").strip()[-400:]
        raise HTTPException(status_code=500, detail=f"FFmpeg 44.1 kHz audio extraction failed: {err}")


def resample_wav_16k_mono(src_wav: Path, dst_wav: Path) -> None:
    """Downmix/resample a WAV (e.g. stems/vocals.wav) to 16 kHz mono PCM for STT, F0, and RMS checks."""
    ffmpeg_bin = _get_ffmpeg_bin()
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_wav),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0 or not dst_wav.is_file():
        err = res.stderr.decode("utf-8", errors="ignore").strip()[-400:]
        raise HTTPException(status_code=500, detail=f"FFmpeg 16 kHz resample failed: {err}")


def prepare_stt_vocals_16k(vocals_wav: Path, stt_wav_out: Path) -> None:
    """
    Create a dynamics-normalized 16 kHz mono WAV from isolated vocals.wav strictly for STT.
    Prevents Deepgram Nova-3 from dropping quiet/distant speech after long pauses.
    """
    ffmpeg_bin = _get_ffmpeg_bin()
    stt_wav_out.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(vocals_wav),
            "-af",
            "highpass=f=120,lowpass=f=7500,afftdn=nf=-25,dynaudnorm=f=150:g=15:p=0.9",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(stt_wav_out),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0 or not stt_wav_out.is_file():
        err = res.stderr.decode("utf-8", errors="ignore").strip()[-400:]
        raise HTTPException(status_code=500, detail=f"FFmpeg STT vocals prep failed: {err}")


def separate_vocals_and_bgm(
    source_44k_wav: Path,
    vocals_out: Path,
    no_vocals_out: Path,
    model_filename: str = DEFAULT_SEPARATION_MODEL,
    force_full_stems: bool = False,
) -> dict[str, str]:
    """
    Separate 44.1 kHz stereo audio into stems/vocals.wav and stems/no_vocals.wav using
    audio-separator (CPU ONNX), keeping all model caches under settings.effective_models_dir
    and explicitly unloading the model afterward.
    """
    if not source_44k_wav.is_file():
        raise HTTPException(status_code=400, detail="Source 44.1 kHz audio not found for separation.")

    models_dir = settings.effective_models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    # Keep any auxiliary caches off C:
    os.environ["TORCH_HOME"] = str(models_dir / "torch_cache")
    os.environ["HF_HOME"] = str(models_dir / "hf_cache")

    try:
        from audio_separator.separator import Separator
    except ImportError as exc:
        if force_full_stems:
            raise HTTPException(
                status_code=500,
                detail="audio-separator is not installed. Run: pip install 'audio-separator[cpu]'",
            ) from exc
        return fast_extract_vocal_and_ducked_bgm(source_44k_wav, vocals_out, no_vocals_out)

    vocals_out.parent.mkdir(parents=True, exist_ok=True)
    no_vocals_out.parent.mkdir(parents=True, exist_ok=True)

    separator = None
    with tempfile.TemporaryDirectory(dir=str(vocals_out.parent)) as tmp_dir:
        try:
            for batch_sz in (4, 1):
                try:
                    separator = Separator(
                        model_file_dir=str(models_dir),
                        output_dir=str(tmp_dir),
                        output_format="WAV",
                        mdx_params={
                            "segment_size": 256,
                            "overlap": 0.25,
                            "batch_size": batch_sz,
                            "hop_length": 1024,
                            "enable_denoise": False,
                        },
                    )
                    separator.load_model(model_filename=model_filename)
                    output_files = separator.separate(str(source_44k_wav))
                    break
                except MemoryError:
                    if separator is not None:
                        del separator
                        separator = None
                    gc.collect()
                    if batch_sz == 1:
                        raise
                except TypeError:
                    # Fallback if installed audio-separator version lacks mdx_params kwarg
                    separator = Separator(
                        model_file_dir=str(models_dir),
                        output_dir=str(tmp_dir),
                        output_format="WAV",
                    )
                    separator.load_model(model_filename=model_filename)
                    output_files = separator.separate(str(source_44k_wav))
                    break

            found_vocals = None
            found_inst = None
            for fname in output_files:
                fpath = Path(fname) if Path(fname).is_absolute() else (Path(tmp_dir) / fname)
                low = fpath.name.lower()
                if "(vocals)" in low or "vocals" in low and "no_vocals" not in low and "instrumental" not in low:
                    found_vocals = fpath
                elif "(instrumental)" in low or "instrumental" in low or "no_vocals" in low:
                    found_inst = fpath

            if not found_vocals or not found_vocals.is_file() or not found_inst or not found_inst.is_file():
                raise HTTPException(
                    status_code=500,
                    detail=f"Stem separation did not produce both vocals and instrumental stems: {output_files}",
                )

            shutil.move(str(found_vocals), str(vocals_out))
            shutil.move(str(found_inst), str(no_vocals_out))
        finally:
            if separator is not None:
                del separator
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    return {
        "model": model_filename,
        "models_dir": str(models_dir),
        "vocals_path": str(vocals_out),
        "no_vocals_path": str(no_vocals_out),
    }


def fast_extract_vocal_and_ducked_bgm(
    source_44k_wav: Path,
    vocals_out: Path,
    no_vocals_out: Path,
) -> dict[str, str]:
    """
    Fast FFmpeg vocal/BGM split (~10x faster than CPU MDX-Net):
    - vocals_out: bandpass-cleaned speech copy for STT & F0 analysis
    - no_vocals_out: center-attenuated / side-channel BGM bed for fast dubbing
    """
    ffmpeg_bin = _get_ffmpeg_bin()
    vocals_out.parent.mkdir(parents=True, exist_ok=True)
    no_vocals_out.parent.mkdir(parents=True, exist_ok=True)

    r_voc = subprocess.run(
        [
            ffmpeg_bin, "-y", "-i", str(source_44k_wav),
            "-af", "highpass=f=100,lowpass=f=8000",
            "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(vocals_out),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if r_voc.returncode != 0 or not vocals_out.is_file():
        shutil.copy2(source_44k_wav, vocals_out)

    r_bg = subprocess.run(
        [
            ffmpeg_bin, "-y", "-i", str(source_44k_wav),
            "-af", "stereotools=mlev=0.12,equalizer=f=1200:t=q:w=1.2:g=-6",
            "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(no_vocals_out),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if r_bg.returncode != 0 or not no_vocals_out.is_file():
        shutil.copy2(source_44k_wav, no_vocals_out)

    return {
        "model": "ffmpeg_fast_ducking",
        "vocals_path": str(vocals_out),
        "no_vocals_path": str(no_vocals_out),
    }
