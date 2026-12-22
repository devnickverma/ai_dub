"""
Optional Google Colab GPU Inference & Direct-Upload Dubbing Worker (IndexTTS-2.5).
Protected by Authorization: Bearer <WORKER_TOKEN> and exposed via Cloudflare Quick Tunnel.
Zero Google Drive usage: all jobs run in ephemeral /content/jobs/<job_id>/ and auto-clean after download.
"""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask

SUPPORTED_LANGS = {"EN", "ZH", "JA", "ES", "AR"}
JOBS_ROOT = Path(os.environ.get("WORKER_JOBS_DIR", "/content/jobs"))

app = FastAPI(title="AI Audio Studio — IndexTTS-2.5 Colab Worker", version="1.1.0")

_cors_raw = os.environ.get("CORS_ORIGINS", "*")
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_TTS_ENGINE = None
_ENGINE_NAME = "indextts-2.5"
_GPU_NAME = "CPU"
_VRAM_GB = 0.0
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _verify_token(authorization: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("WORKER_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=500, detail="WORKER_TOKEN is not configured on worker.")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    provided = authorization.removeprefix("Bearer ").strip()
    if provided != expected:
        raise HTTPException(status_code=403, detail="Invalid worker token.")


def _ensure_tts_loaded():
    global _TTS_ENGINE, _ENGINE_NAME, _GPU_NAME, _VRAM_GB
    if _TTS_ENGINE is not None:
        return _TTS_ENGINE

    import torch

    if torch.cuda.is_available():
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

    init_kwargs = {
        "cfg_path": cfg_path,
        "model_dir": ckpt_dir,
        "use_fp16": use_fp16,
        "use_cuda_kernel": torch.cuda.is_available(),
    }
    import inspect

    sig = inspect.signature(IndexTTS2.__init__).parameters
    if "use_bf16" in sig:
        init_kwargs["use_bf16"] = use_bf16
    if "use_qwen_emo" in sig:
        init_kwargs["use_qwen_emo"] = False

    _TTS_ENGINE = IndexTTS2(**init_kwargs)
    return _TTS_ENGINE


@app.on_event("startup")
def _startup() -> None:
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("INDEXTTS_PRELOAD", "1") == "1":
        _ensure_tts_loaded()


@app.get("/health", dependencies=[Depends(_verify_token)])
def health() -> dict:
    engine = _ensure_tts_loaded()
    return {
        "status": "ok",
        "engine": _ENGINE_NAME,
        "gpu": _GPU_NAME,
        "vram_gb": _VRAM_GB,
        "ready": engine is not None,
        "storage_mode": "ephemeral_local_only",
    }


def _run_tts_infer(
    engine: Any,
    ref_path: Path,
    text: str,
    out_path: Path,
    lang_code: str,
    emo_alpha: float,
    duration_factor: float,
    parsed_vector: Optional[list[float]] = None,
) -> None:
    import inspect

    infer_sig = inspect.signature(engine.infer).parameters
    infer_kwargs = {
        "spk_audio_prompt": str(ref_path),
        "text": text,
        "output_path": str(out_path),
        "emo_alpha": emo_alpha,
        "verbose": False,
    }
    if "lang" in infer_sig:
        infer_kwargs["lang"] = lang_code
    if "emo_vector" in infer_sig and parsed_vector is not None:
        infer_kwargs["emo_vector"] = parsed_vector
    if "duration_factor" in infer_sig:
        infer_kwargs["duration_factor"] = duration_factor
    if "use_emo_text" in infer_sig:
        infer_kwargs["use_emo_text"] = False

    engine.infer(**infer_kwargs)
    if not out_path.is_file():
        raise RuntimeError("IndexTTS2 failed to produce output WAV.")


@app.post("/synthesize", dependencies=[Depends(_verify_token)])
async def synthesize(
    text: str = Form(...),
    lang: str = Form("EN"),
    emo_alpha: float = Form(0.6),
    emo_vector: Optional[str] = Form(default=None),
    duration_factor: float = Form(1.0),
    speaker_wav: Optional[UploadFile] = File(default=None),
) -> Response:
    clean_text = (text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="text must not be empty.")

    lang_code = (lang or "EN").strip().upper()
    if lang_code not in SUPPORTED_LANGS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported lang '{lang_code}'. IndexTTS-2.5 supports: {', '.join(sorted(SUPPORTED_LANGS))}.",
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

    engine = _ensure_tts_loaded()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if speaker_wav is not None:
            ref_path = tmp / "ref.wav"
            ref_bytes = await speaker_wav.read()
            if not ref_bytes:
                raise HTTPException(status_code=400, detail="Uploaded speaker_wav is empty.")
            ref_path.write_bytes(ref_bytes)
        else:
            default_ref = Path(os.environ.get("INDEXTTS_DEFAULT_REF", "/content/index-tts/examples/voice_01.wav"))
            if not default_ref.is_file():
                raise HTTPException(status_code=500, detail="Default reference audio examples/voice_01.wav not found.")
            ref_path = default_ref

        out_path = tmp / "out.wav"
        _run_tts_infer(engine, ref_path, clean_text, out_path, lang_code, clamped_alpha, clamped_dur, parsed_vector)
        wav_bytes = out_path.read_bytes()

    return Response(content=wav_bytes, media_type="audio/wav")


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
        ref_wav = job_dir / "ref.wav"
        dub_wav = job_dir / "dub.wav"
        out_video = job_dir / "output.mp4"

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(in_video), "-vn", "-ac", "1", "-ar", "24000", "-t", "8", str(ref_wav)],
            capture_output=True,
        )
        default_ref = Path(os.environ.get("INDEXTTS_DEFAULT_REF", "/content/index-tts/examples/voice_01.wav"))
        use_ref = ref_wav if ref_wav.is_file() and ref_wav.stat().st_size > 1000 else default_ref

        with _JOBS_LOCK:
            _JOBS[job_id]["progress"] = 50

        engine = _ensure_tts_loaded()
        _run_tts_infer(engine, use_ref, text_override, dub_wav, lang_code, emo_alpha, 1.0)

        with _JOBS_LOCK:
            _JOBS[job_id]["progress"] = 80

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
