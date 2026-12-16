"""Dynamic 4-phase model & environment provisioning for AI Video Dubbing Studio.

Supports both full download (`python setup_modules.py`) and fast fresh-session
retrieval from Google Drive (`python setup_modules.py --link-from-drive`),
emitting structured @@SETUP JSON progress events alongside flushed stdout logs.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TOTAL_PHASES = 4
INDEX_TTS_DIR = "/content/index-tts"
VENV_PYTHON = f"{INDEX_TTS_DIR}/.venv/bin/python"
HF_BIN = f"{INDEX_TTS_DIR}/.venv/bin/hf"
DRIVE_AI_DIR = os.environ.get("AI_DUB_DRIVE_DIR", "/content/drive/MyDrive/AI")
DRIVE_MODELS_DIR = os.path.join(DRIVE_AI_DIR, ".models")


def emit_setup(phase: int, label: str, percent: int, detail: str = "") -> None:
    payload = {
        "phase": phase,
        "total_phases": TOTAL_PHASES,
        "label": label,
        "percent": int(min(100, max(0, percent))),
        "detail": detail,
    }
    print(f"@@SETUP {json.dumps(payload, ensure_ascii=False)}", flush=True)


def log(msg: str) -> None:
    print(msg, flush=True)


def run_streamed(cmd: list[str], cwd: str | None = None) -> None:
    """Run a shell/CLI command and stream its combined stdout/stderr live."""
    log(f"$ {' '.join(cmd)}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in iter(proc.stdout.readline, ""):
        stripped = line.rstrip("\r\n")
        if stripped:
            print(stripped, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def _ensure_system_tools() -> None:
    emit_setup(1, "System Tools & uv", 5, "Installing ffmpeg, ninja-build, and uv...")
    log("Phase 1/4: Installing system tools (ffmpeg, ninja-build) and uv...")
    run_streamed(["apt-get", "update", "-qq"])
    run_streamed(["apt-get", "install", "-y", "-qq", "ffmpeg", "ninja-build", "curl"])
    run_streamed([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"])
    for d in ("/content/input", "/content/output", "/content/work_temp"):
        os.makedirs(d, exist_ok=True)
    emit_setup(1, "System Tools & uv", 25, "System tools ready.")


def _ensure_index_tts_env() -> None:
    emit_setup(2, "IndexTTS-2.5 Environment", 30, "Cloning IndexTTS-2.5 and syncing .venv...")
    log("Phase 2/4: Setting up IndexTTS-2.5 isolated environment & dependencies...")
    if not os.path.isdir(os.path.join(INDEX_TTS_DIR, ".git")):
        run_streamed(["rm", "-rf", INDEX_TTS_DIR])
        run_streamed(["git", "clone", "https://github.com/index-tts/index-tts.git", INDEX_TTS_DIR])
    run_streamed(["uv", "sync"], cwd=INDEX_TTS_DIR)

    emit_setup(2, "IndexTTS-2.5 Environment", 45, "Installing Demucs, Deepgram, Gemini, RapidOCR, Whisper...")
    run_streamed([
        "uv", "pip", "install", "--python", VENV_PYTHON,
        "demucs", "deepgram-sdk", "google-genai", "pydantic", "pydub",
        "huggingface_hub[cli]", "rapidocr-onnxruntime", "openai-whisper",
        "opencv-python>=4.10.0.84", "numpy==2.2.6",
        "fastapi", "uvicorn[standard]", "python-multipart",
        "sqlalchemy>=2.0.0", "bcrypt>=4.1.0", "PyJWT>=2.8.0",
    ])
    emit_setup(2, "IndexTTS-2.5 Environment", 55, "Python environment synced.")


def _symlink_from_drive(drive_src: str, local_dst: str, label: str) -> None:
    if not os.path.exists(drive_src):
        log(f" -> Skipping {label}: not found in Drive cache ({drive_src})")
        return
    if os.path.islink(local_dst):
        os.unlink(local_dst)
    elif os.path.exists(local_dst):
        shutil.rmtree(local_dst, ignore_errors=True)
    os.makedirs(os.path.dirname(local_dst), exist_ok=True)
    os.symlink(drive_src, local_dst)
    log(f" -> Linked {label}: {local_dst} -> {drive_src}")


def link_from_drive_flow() -> None:
    """Install lightweight runtime if missing, then symlink all cached models from Drive."""
    if not os.path.isfile(VENV_PYTHON) or shutil.which("ffmpeg") is None:
        _ensure_system_tools()
        _ensure_index_tts_env()
    else:
        emit_setup(1, "System Tools & uv", 25, "Runtime tools already present.")
        emit_setup(2, "IndexTTS-2.5 Environment", 55, "IndexTTS-2.5 .venv already present.")

    emit_setup(3, "Link Drive Models", 65, "Symlinking checkpoints & caches from Google Drive...")
    log("Phase 3/4: Symlinking cached model weights from Google Drive (zero re-download)...")
    home = os.path.expanduser("~")
    links = [
        (os.path.join(DRIVE_MODELS_DIR, "index-tts", "checkpoints"), os.path.join(INDEX_TTS_DIR, "checkpoints"), "IndexTTS-2.5 Checkpoints"),
        (os.path.join(DRIVE_MODELS_DIR, "huggingface"), os.path.join(home, ".cache", "huggingface"), "HuggingFace Cache"),
        (os.path.join(DRIVE_MODELS_DIR, "whisper"), os.path.join(home, ".cache", "whisper"), "Whisper Cache"),
        (os.path.join(DRIVE_MODELS_DIR, "torch"), os.path.join(home, ".cache", "torch"), "Torch / Demucs Cache"),
        (os.path.join(DRIVE_MODELS_DIR, "bigvgan_build"), os.path.join(home, ".cache", "torch_extensions"), "BigVGAN CUDA Build"),
    ]
    for drive_src, local_dst, label in links:
        _symlink_from_drive(drive_src, local_dst, label)

    ckpt_cfg = os.path.join(INDEX_TTS_DIR, "checkpoints", "config.yaml")
    if not os.path.isfile(ckpt_cfg):
        raise FileNotFoundError(f"Drive checkpoints missing after link: {ckpt_cfg}")

    emit_setup(4, "Verify Runtime", 85, "Verifying GPU & RapidOCR...")
    log("Phase 4/4: Verifying linked models & GPU readiness...")
    verify_code = """import sys, torch
sys.path.append("/content/index-tts")
from rapidocr_onnxruntime import RapidOCR
_ = RapidOCR()
print(f" -> Linked runtime verified! GPU: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
"""
    verify_path = Path("/tmp/verify_linked_models.py")
    verify_path.write_text(verify_code, encoding="utf-8")
    run_streamed([VENV_PYTHON, str(verify_path)])

    emit_setup(4, "Complete", 100, "Cached models linked from Google Drive.")
    log("Setup complete! Linked cached models from Google Drive.")


def full_download_flow() -> None:
    _ensure_system_tools()
    _ensure_index_tts_env()

    emit_setup(3, "Model Checkpoints", 60, "Downloading IndexTeam/IndexTTS-2.5 checkpoints...")
    log("Phase 3/4: Downloading IndexTTS-2.5 model checkpoints...")
    ckpt_dir = os.path.join(INDEX_TTS_DIR, "checkpoints")
    run_streamed([HF_BIN, "download", "IndexTeam/IndexTTS-2.5", "--local-dir", ckpt_dir])
    emit_setup(3, "Model Checkpoints", 75, "IndexTTS-2.5 checkpoints downloaded.")

    emit_setup(4, "Compile & Pre-Warm", 80, "Initializing IndexTTS2, BigVGAN CUDA, RapidOCR, htdemucs, Whisper...")
    log("Phase 4/4: Compiling BigVGAN CUDA kernel and pre-warming auxiliary models...")
    prewarm_code = """import sys
import torch

sys.path.append("/content/index-tts")
print(" -> Initializing IndexTTS2 (w2v-bert-2.0, MaskGCT, CAMPPlus, BigVGAN CUDA, WeText FSTs)...", flush=True)
from indextts.infer_v2_5 import IndexTTS2
tts = IndexTTS2(
    cfg_path="/content/index-tts/checkpoints/config.yaml",
    model_dir="/content/index-tts/checkpoints",
    use_bf16=torch.cuda.is_bf16_supported(),
)
del tts
torch.cuda.empty_cache()

print(" -> Initializing RapidOCR...", flush=True)
from rapidocr_onnxruntime import RapidOCR
_ = RapidOCR()

print(" -> Downloading Demucs (htdemucs)...", flush=True)
from demucs.pretrained import get_model
_ = get_model("htdemucs")

print(" -> Downloading Whisper (turbo)...", flush=True)
import whisper
_w = whisper.load_model("turbo")
del _w
torch.cuda.empty_cache()

print(f" -> GPU Ready: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
"""
    prewarm_path = Path("/tmp/prewarm_models_studio.py")
    prewarm_path.write_text(prewarm_code, encoding="utf-8")
    run_streamed([VENV_PYTHON, str(prewarm_path)])

    emit_setup(4, "Complete", 100, "All AI models and CUDA kernels are ready.")
    log("Setup complete! All essential AI modules are ready.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="AI Dubbing Studio Module Provisioner")
    parser.add_argument(
        "--link-from-drive",
        action="store_true",
        help="Install lightweight runtime if missing and symlink cached models from Google Drive",
    )
    args = parser.parse_args()
    if args.link_from_drive:
        link_from_drive_flow()
    else:
        full_download_flow()


if __name__ == "__main__":
    main()
