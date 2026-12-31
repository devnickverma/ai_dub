"""
Google Colab T4 GPU Inference & Direct-Upload Dubbing Worker.
Protected by Authorization: Bearer <WORKER_TOKEN> and exposed via Cloudflare Quick Tunnel.
Zero Google Drive usage: ephemeral /content/jobs/<job_id>/ with auto-cleanup after download.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask

SUPPORTED_LANGS = {"EN", "ZH", "JA", "ES", "AR"}
JOBS_ROOT = Path(os.environ.get("WORKER_JOBS_DIR", "/content/jobs"))
REF_CACHE_DIR = JOBS_ROOT / "_ref_cache"

_TTS_ENGINE = None
_TTS_LOCK = threading.Lock()
_TTS_LOADING = False
_LOAD_ERROR: Optional[str] = None
_ENGINE_NAME = "indextts-2.5"
_GPU_NAME = "CPU"
_VRAM_GB = 0.0
_VOICE_STATE_CACHE: dict[str, Any] = {}
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _preload_tts_bg() -> None:
    try:
        _ensure_tts_loaded()
    except Exception as exc:
        print(f"[WORKER] Background preload failed: {type(exc).__name__}: {exc}", flush=True)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if os.environ.get("INDEXTTS_PRELOAD", "1") == "1":
        threading.Thread(target=_preload_tts_bg, daemon=True).start()
    yield


app = FastAPI(title="AI Audio Studio — Cloud GPU Worker", version="1.3.0", lifespan=_lifespan)

_cors_raw = os.environ.get("CORS_ORIGINS", "*")
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _verify_token(authorization: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("WORKER_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=500, detail="WORKER_TOKEN is not configured on worker.")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    provided = authorization.removeprefix("Bearer ").strip()
    if provided != expected:
        raise HTTPException(status_code=403, detail="Invalid worker token.")


def build_indextts_init_kwargs(
    cls_or_fn: Any,
    cfg_path: str,
    ckpt_dir: str,
    use_fp16: bool,
    use_bf16: bool,
    use_cuda_kernel: bool,
) -> dict[str, Any]:
    """Filter IndexTTS2.__init__ kwargs dynamically against its actual Python signature."""
    import inspect

    sig = inspect.signature(cls_or_fn).parameters
    init_kwargs: dict[str, Any] = {}
    if "cfg_path" in sig:
        init_kwargs["cfg_path"] = cfg_path
    elif "config_path" in sig:
        init_kwargs["config_path"] = cfg_path
    if "model_dir" in sig:
        init_kwargs["model_dir"] = ckpt_dir

    if "use_fp16" in sig:
        init_kwargs["use_fp16"] = use_fp16
    elif "is_fp16" in sig:
        init_kwargs["is_fp16"] = use_fp16

    optional = {
        "use_bf16": use_bf16,
        "use_cuda_kernel": use_cuda_kernel,
        "use_qwen_emo": False,
        "use_deepspeed": False,
        "low_mem": False,
    }
    for k, v in optional.items():
        if k in sig:
            init_kwargs[k] = v
    return init_kwargs


def build_indextts_infer_kwargs(
    infer_fn: Any,
    ref_path: Path,
    text: str,
    out_path: Path,
    lang_code: str,
    emo_alpha: float,
    duration_factor: float,
    parsed_vector: Optional[list[float]] = None,
    emo_audio_path: Optional[Path] = None,
    emo_text: Optional[str] = None,
) -> dict[str, Any]:
    """Filter engine.infer kwargs dynamically against its actual Python signature."""
    import inspect

    infer_sig = inspect.signature(infer_fn).parameters
    clean_emo_text = (emo_text or "").strip()
    candidates: dict[str, Any] = {
        "spk_audio_prompt": str(ref_path),
        "text": text,
        "output_path": str(out_path),
        "emo_alpha": emo_alpha,
        "verbose": False,
        "lang": lang_code,
        "duration_factor": duration_factor,
        "use_emo_text": bool(clean_emo_text and "emo_text" in infer_sig and emo_audio_path is None),
    }
    if emo_audio_path is not None and emo_audio_path.is_file() and "emo_audio_prompt" in infer_sig:
        candidates["emo_audio_prompt"] = str(emo_audio_path)
    if clean_emo_text and "emo_text" in infer_sig:
        candidates["emo_text"] = clean_emo_text
    if parsed_vector is not None:
        candidates["emo_vector"] = parsed_vector
    return {k: v for k, v in candidates.items() if k in infer_sig}


def _ensure_tts_loaded():
    global _TTS_ENGINE, _TTS_LOADING, _LOAD_ERROR, _ENGINE_NAME, _GPU_NAME, _VRAM_GB
    if _TTS_ENGINE is not None:
        return _TTS_ENGINE

    with _TTS_LOCK:
        if _TTS_ENGINE is not None:
            return _TTS_ENGINE
        _TTS_LOADING = True
        _LOAD_ERROR = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
                torch.set_float32_matmul_precision("high")
                _GPU_NAME = torch.cuda.get_device_name(0)
                _VRAM_GB = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
                major, _ = torch.cuda.get_device_capability(0)
                use_bf16 = major >= 8  # L4 / A100 only; False on Colab T4 (sm_75)
                use_fp16 = not use_bf16
            else:
                use_bf16 = False
                use_fp16 = False

            try:
                from indextts.utils.examples_downloader import ensure_examples_available

                ensure_examples_available()
            except Exception as exc:
                print(f"[WORKER] ensure_examples_available warning: {exc}", flush=True)

            ckpt_dir = os.environ.get("INDEXTTS_CKPT_DIR", "/content/index-tts/checkpoints")
            cfg_path = os.path.join(ckpt_dir, "config.yaml")

            try:
                from indextts.infer_v2_5 import IndexTTS2

                _ENGINE_NAME = "indextts-2.5"
            except ImportError:
                from indextts.infer_v2 import IndexTTS2

                _ENGINE_NAME = "indextts-2"

            init_kwargs = build_indextts_init_kwargs(
                IndexTTS2.__init__,
                cfg_path=cfg_path,
                ckpt_dir=ckpt_dir,
                use_fp16=use_fp16,
                use_bf16=use_bf16,
                use_cuda_kernel=torch.cuda.is_available(),
            )
            _TTS_ENGINE = IndexTTS2(**init_kwargs)
            return _TTS_ENGINE
        except Exception as exc:
            _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            _TTS_LOADING = False


@app.get("/")
def root_status() -> dict:
    return {
        "status": "ok",
        "service": "ai-dub-colab-worker",
        "engine": _ENGINE_NAME,
        "gpu": _GPU_NAME,
        "vram_gb": _VRAM_GB,
        "ready": _TTS_ENGINE is not None,
        "loading": _TTS_LOADING,
        "load_error": _LOAD_ERROR,
    }


@app.get("/health", dependencies=[Depends(_verify_token)])
def health() -> dict:
    return {
        "status": "ok",
        "engine": _ENGINE_NAME,
        "gpu": _GPU_NAME,
        "vram_gb": _VRAM_GB,
        "ready": _TTS_ENGINE is not None,
        "loading": _TTS_LOADING,
        "load_error": _LOAD_ERROR,
        "cached_voices": len(_VOICE_STATE_CACHE),
        "storage_mode": "ephemeral_local_only",
    }


def _separate_vocals_gpu_or_fast(in_video: Path, job_dir: Path) -> tuple[Path, Optional[Path]]:
    """Extract 44.1kHz stereo audio and run fast GPU stem separation if CUDA + demucs are available."""
    src_44k = job_dir / "src_44k.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(in_video), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(src_44k)],
        capture_output=True,
        check=True,
    )
    try:
        import torch

        if torch.cuda.is_available():
            demucs_out = job_dir / "demucs"
            res = subprocess.run(
                [
                    sys.executable, "-m", "demucs",
                    "-n", "htdemucs",
                    "--two-stems", "vocals",
                    "-d", "cuda",
                    "--shifts", "0",
                    "--overlap", "0.1",
                    "-o", str(demucs_out),
                    str(src_44k),
                ],
                capture_output=True,
                timeout=180,
            )
            if res.returncode == 0:
                voc = next(demucs_out.rglob("vocals.wav"), None)
                no_voc = next(demucs_out.rglob("no_vocals.wav"), None)
                if voc and voc.is_file():
                    return voc, no_voc
    except Exception:
        pass
    return src_44k, None


def _cache_speaker_ref_key(ref_path: Path) -> str:
    st = ref_path.stat()
    key = f"{ref_path.resolve()}::{st.st_mtime_ns}:{st.st_size}"
    if key not in _VOICE_STATE_CACHE:
        if len(_VOICE_STATE_CACHE) > 64:
            _VOICE_STATE_CACHE.clear()
        _VOICE_STATE_CACHE[key] = str(ref_path)
    return key


def _run_tts_infer(
    engine: Any,
    ref_path: Path,
    text: str,
    out_path: Path,
    lang_code: str,
    emo_alpha: float,
    duration_factor: float,
    parsed_vector: Optional[list[float]] = None,
    emo_audio_path: Optional[Path] = None,
    emo_text: Optional[str] = None,
) -> bool:
    import torch

    _cache_speaker_ref_key(ref_path)
    infer_kwargs = build_indextts_infer_kwargs(
        engine.infer,
        ref_path=ref_path,
        text=text,
        out_path=out_path,
        lang_code=lang_code,
        emo_alpha=emo_alpha,
        duration_factor=duration_factor,
        parsed_vector=parsed_vector,
        emo_audio_path=emo_audio_path,
        emo_text=emo_text,
    )
    emo_applied = bool("emo_audio_prompt" in infer_kwargs or "emo_text" in infer_kwargs or "emo_vector" in infer_kwargs)

    with torch.inference_mode():
        engine.infer(**infer_kwargs)
    if not out_path.is_file():
        raise RuntimeError("GPU TTS failed to produce output WAV.")
    return emo_applied


def _select_distinct_fallback_ref(speaker_gender: str, speaker_index: int, default_ref: Path) -> Path:
    """Pick a distinct fallback example WAV per (gender, speaker_index) instead of collapsing all speakers to voice_01."""
    examples_dir = default_ref.parent
    candidates = sorted(p for p in examples_dir.glob("voice_*.wav") if p.is_file() and p.stat().st_size > 4000)
    if not candidates:
        return default_ref
    g = (speaker_gender or "").strip().lower()
    offset = 1 if g == "female" else 0
    idx = (max(0, int(speaker_index)) * 2 + offset) % len(candidates)
    return candidates[idx]


def _cast_manifest_path() -> Path:
    return REF_CACHE_DIR / "cast_manifest.json"


def _update_cast_manifest(
    ref_hash: str,
    byte_len: int,
    speaker_index: Optional[int] = None,
    speaker_gender: Optional[str] = None,
) -> None:
    if not ref_hash:
        return
    REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mpath = _cast_manifest_path()
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    except Exception:
        manifest = {}
    entry = manifest.get(ref_hash, {})
    entry["ref_hash"] = ref_hash
    entry["bytes"] = int(byte_len)
    entry["updated_at"] = round(time.time(), 3)
    if speaker_index is not None:
        entry["speaker_index"] = int(speaker_index)
    if speaker_gender:
        entry["speaker_gender"] = str(speaker_gender).strip().lower()
    manifest[ref_hash] = entry
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _measure_wav_telemetry(wav_bytes: bytes) -> tuple[float, float]:
    """Return (duration_sec, rms_db) for 16-bit PCM WAV bytes."""
    import io
    import math
    import struct
    import wave

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate() or 24000
            nch = wf.getnchannels() or 1
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
        if not raw or nframes <= 0:
            return 0.0, -100.0
        dur = round(float(nframes) / float(sr), 3)
        step = 2 * nch
        total_sq = 0.0
        cnt = 0
        for i in range(0, len(raw) - step + 1, step):
            val = struct.unpack_from("<h", raw, i)[0] / 32768.0
            total_sq += val * val
            cnt += 1
        rms = math.sqrt(total_sq / max(1, cnt))
        rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 2)
        return dur, rms_db
    except Exception:
        return 0.0, -100.0


@app.get("/refs/manifest", dependencies=[Depends(_verify_token)])
def get_cast_manifest() -> dict[str, Any]:
    mpath = _cast_manifest_path()
    if not mpath.is_file():
        return {"entries": {}}
    try:
        return {"entries": json.loads(mpath.read_text(encoding="utf-8"))}
    except Exception:
        return {"entries": {}}


@app.post("/refs/upload", dependencies=[Depends(_verify_token)])
async def upload_reference_wav(speaker_wav: UploadFile = File(...)) -> dict[str, Any]:
    """Cache a speaker reference WAV on Colab by SHA-256 hash so lines do not re-upload audio."""
    ref_bytes = await speaker_wav.read()
    if not ref_bytes:
        raise HTTPException(status_code=400, detail="Uploaded speaker_wav is empty.")
    REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ref_hash = hashlib.sha256(ref_bytes).hexdigest()[:16]
    ref_path = REF_CACHE_DIR / f"ref_{ref_hash}_24k.wav"
    if not ref_path.is_file():
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_ref = Path(tmpdir) / "raw_ref.wav"
            raw_ref.write_bytes(ref_bytes)
            conv = subprocess.run(
                ["ffmpeg", "-y", "-i", str(raw_ref), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(ref_path)],
                capture_output=True,
            )
            if conv.returncode != 0 or not ref_path.is_file() or ref_path.stat().st_size < 4000:
                ref_path.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="Failed to normalize reference WAV.")
    _update_cast_manifest(ref_hash, ref_path.stat().st_size)
    return {"ref_hash": ref_hash, "cached": True, "bytes": ref_path.stat().st_size}


@app.post("/synthesize", dependencies=[Depends(_verify_token)])
async def synthesize(
    text: str = Form(...),
    lang: str = Form("EN"),
    emo_alpha: float = Form(0.55),
    emo_vector: Optional[str] = Form(default=None),
    emo_text: Optional[str] = Form(default=None),
    duration_factor: float = Form(1.0),
    speaker_ref_hash: Optional[str] = Form(default=None),
    speaker_gender: Optional[str] = Form(default=None),
    speaker_index: int = Form(0),
    speaker_wav: Optional[UploadFile] = File(default=None),
    emo_audio: Optional[UploadFile] = File(default=None),
) -> Response:
    clean_text = (text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="text must not be empty.")

    lang_code = (lang or "EN").strip().upper()
    if lang_code not in SUPPORTED_LANGS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported lang '{lang_code}'. Supported: {', '.join(sorted(SUPPORTED_LANGS))}.",
        )

    clamped_alpha = max(0.0, min(1.0, float(emo_alpha)))
    clamped_dur = max(0.7, min(1.4, float(duration_factor)))

    parsed_vector = None
    if emo_vector:
        try:
            vec = json.loads(emo_vector)
            if isinstance(vec, list) and len(vec) == 8:
                parsed_vector = [float(x) for x in vec]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid emo_vector JSON: {exc}") from exc

    try:
        engine = _ensure_tts_loaded()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Colab worker model failed to load ({type(exc).__name__}): {exc}",
        ) from exc

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        default_ref = Path(os.environ.get("INDEXTTS_DEFAULT_REF", "/content/index-tts/examples/voice_01.wav"))
        clean_ref_hash = (speaker_ref_hash or "").strip()
        cached_by_hash = REF_CACHE_DIR / f"ref_{clean_ref_hash}_24k.wav" if clean_ref_hash else None
        if cached_by_hash is not None and cached_by_hash.is_file() and cached_by_hash.stat().st_size >= 4000:
            ref_path = cached_by_hash
        elif speaker_wav is not None:
            ref_bytes = await speaker_wav.read()
            if not ref_bytes:
                raise HTTPException(status_code=400, detail="Uploaded speaker_wav is empty.")
            REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            ref_hash = hashlib.sha256(ref_bytes).hexdigest()[:16]
            ref_path = REF_CACHE_DIR / f"ref_{ref_hash}_24k.wav"
            if not ref_path.is_file():
                raw_ref = tmp / "raw_ref.wav"
                raw_ref.write_bytes(ref_bytes)
                conv = subprocess.run(
                    ["ffmpeg", "-y", "-i", str(raw_ref), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(ref_path)],
                    capture_output=True,
                )
                if conv.returncode != 0 or not ref_path.is_file() or ref_path.stat().st_size < 4000:
                    ref_path.unlink(missing_ok=True)
                    ref_path = _select_distinct_fallback_ref(speaker_gender or "", speaker_index, default_ref)
        else:
            ref_path = _select_distinct_fallback_ref(speaker_gender or "", speaker_index, default_ref)
            if not ref_path.is_file():
                raise HTTPException(status_code=500, detail="Default reference audio not found.")

        emo_audio_path: Optional[Path] = None
        if emo_audio is not None:
            emo_bytes = await emo_audio.read()
            if emo_bytes and len(emo_bytes) > 1000:
                raw_emo = tmp / "raw_emo.wav"
                norm_emo = tmp / "norm_emo_24k.wav"
                raw_emo.write_bytes(emo_bytes)
                conv_emo = subprocess.run(
                    ["ffmpeg", "-y", "-i", str(raw_emo), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(norm_emo)],
                    capture_output=True,
                )
                if conv_emo.returncode == 0 and norm_emo.is_file() and norm_emo.stat().st_size > 1000:
                    emo_audio_path = norm_emo

        print(f"[SYNTH] speaker_idx={speaker_index} gender={speaker_gender or 'unknown'} ref={ref_path.name} emo={emo_audio_path is not None}", flush=True)

        out_path = tmp / "out.wav"
        try:
            emo_applied = _run_tts_infer(
                engine,
                ref_path,
                clean_text,
                out_path,
                lang_code,
                clamped_alpha,
                clamped_dur,
                parsed_vector,
                emo_audio_path=emo_audio_path,
                emo_text=emo_text,
            )
            wav_bytes = out_path.read_bytes()
        except HTTPException:
            raise
        except Exception as exc:
            import traceback

            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"Colab worker synthesis error ({type(exc).__name__}): {exc}",
            ) from exc

    used_ref_hash = (speaker_ref_hash or "").strip() or ref_path.stem
    _update_cast_manifest(used_ref_hash, ref_path.stat().st_size if ref_path.is_file() else 0, speaker_index, speaker_gender)
    dur_sec, rms_db = _measure_wav_telemetry(wav_bytes)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Dub-Duration-Sec": str(dur_sec),
            "X-Dub-Rms-Db": str(rms_db),
            "X-Dub-Ref-Hash": used_ref_hash,
            "X-Dub-Emo-Applied": "true" if emo_applied else "false",
        },
    )


def _cleanup_job_dir(job_id: str, job_dir: Path) -> None:
    shutil.rmtree(job_dir, ignore_errors=True)
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id]["cleaned"] = True


def _process_direct_job(job_id: str, job_dir: Path, lang_code: str, text_override: str, emo_alpha: float) -> None:
    try:
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "running"
            _JOBS[job_id]["progress"] = 20

        in_video = job_dir / "input.mp4"
        voc_wav, no_voc_wav = _separate_vocals_gpu_or_fast(in_video, job_dir)
        ref_wav = job_dir / "ref_8s.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(voc_wav), "-ac", "1", "-ar", "24000", "-t", "8", str(ref_wav)],
            capture_output=True,
        )
        default_ref = Path(os.environ.get("INDEXTTS_DEFAULT_REF", "/content/index-tts/examples/voice_01.wav"))
        use_ref = ref_wav if ref_wav.is_file() and ref_wav.stat().st_size > 1000 else default_ref

        with _JOBS_LOCK:
            _JOBS[job_id]["progress"] = 50

        dub_wav = job_dir / "dub.wav"
        engine = _ensure_tts_loaded()
        _run_tts_infer(engine, use_ref, text_override, dub_wav, lang_code, emo_alpha, 1.0)

        with _JOBS_LOCK:
            _JOBS[job_id]["progress"] = 82

        out_video = job_dir / "output.mp4"
        if no_voc_wav and no_voc_wav.is_file():
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(in_video),
                    "-i", str(dub_wav),
                    "-i", str(no_voc_wav),
                    "-filter_complex", "[1:a]aresample=24000,apad[v];[2:a]aresample=24000,volume=0.20[bg];[v][bg]amix=inputs=2:duration=first[aout]",
                    "-map", "0:v:0",
                    "-map", "[aout]",
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-shortest",
                    str(out_video),
                ],
                capture_output=True,
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(in_video),
                    "-i", str(dub_wav),
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-ar", "24000",
                    "-shortest",
                    str(out_video),
                ],
                capture_output=True,
                check=True,
            )

        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "completed"
            _JOBS[job_id]["progress"] = 100
            _JOBS[job_id]["download_url"] = f"/jobs/{job_id}/download"
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "failed"
            _JOBS[job_id]["error"] = f"{type(exc).__name__}: {exc}"


@app.post("/jobs/upload", dependencies=[Depends(_verify_token)])
async def upload_dub_job(
    file: UploadFile = File(...),
    lang: str = Form("EN"),
    text: str = Form("Direct GPU dubbing job completed."),
    emo_alpha: float = Form(0.6),
) -> dict:
    lang_code = (lang or "EN").strip().upper()
    if lang_code not in SUPPORTED_LANGS:
        raise HTTPException(status_code=400, detail=f"Unsupported lang '{lang_code}'.")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    in_video = job_dir / "input.mp4"
    in_bytes = await file.read()
    if not in_bytes:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    in_video.write_bytes(in_bytes)

    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 5,
            "lang": lang_code,
            "download_url": None,
            "error": None,
            "cleaned": False,
        }

    t = threading.Thread(
        target=_process_direct_job,
        args=(job_id, job_dir, lang_code, (text or "").strip() or "Dubbing complete.", max(0.0, min(1.0, float(emo_alpha)))),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}", dependencies=[Depends(_verify_token)])
def get_job_status(job_id: str) -> dict:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


@app.get("/jobs/{job_id}/download", dependencies=[Depends(_verify_token)])
def download_job_output(job_id: str) -> FileResponse:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job["status"] != "completed":
            raise HTTPException(status_code=409, detail=f"Job status is '{job['status']}', not completed.")

    job_dir = JOBS_ROOT / job_id
    out_video = job_dir / "output.mp4"
    if not out_video.is_file():
        raise HTTPException(status_code=410, detail="Job output already cleaned up.")

    return FileResponse(
        path=str(out_video),
        media_type="video/mp4",
        filename=f"dubbed_{job_id}.mp4",
        background=BackgroundTask(_cleanup_job_dir, job_id, job_dir),
    )


@app.delete("/jobs/{job_id}", dependencies=[Depends(_verify_token)])
def delete_job(job_id: str) -> dict:
    job_dir = JOBS_ROOT / job_id
    _cleanup_job_dir(job_id, job_dir)
    return {"job_id": job_id, "cleaned": True}
