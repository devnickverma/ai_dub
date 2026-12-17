"""Dynamic 4-phase local model & environment provisioning for AI Video Dubbing Studio.

Installs system tools, IndexTTS-2.5 environment, model checkpoints, and pre-warms
IndexTTS2 (BigVGAN CUDA + WeText FSTs), RapidOCR, htdemucs, and Whisper turbo
on local Colab disk (/content), emitting structured @@SETUP JSON progress events.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

TOTAL_PHASES = 4
INDEX_TTS_DIR = "/content/index-tts"
VENV_PYTHON = f"{INDEX_TTS_DIR}/.venv/bin/python"
HF_BIN = f"{INDEX_TTS_DIR}/.venv/bin/hf"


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


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    # ------------------------------------------------------------------
    # Phase 1/4: System Tools & uv
    # ------------------------------------------------------------------
    emit_setup(1, "System Tools & uv", 5, "Installing ffmpeg, ninja-build, and uv...")
    log("Phase 1/4: Installing system tools (ffmpeg, ninja-build) and uv...")
    run_streamed(["apt-get", "update", "-qq"])
    run_streamed(["apt-get", "install", "-y", "-qq", "ffmpeg", "ninja-build", "curl"])
    run_streamed([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"])
    for d in ("/content/input", "/content/output", "/content/work_temp"):
        os.makedirs(d, exist_ok=True)
    emit_setup(1, "System Tools & uv", 25, "System tools ready.")

    # ------------------------------------------------------------------
    # Phase 2/4: IndexTTS-2.5 Environment & Python Dependencies
    # ------------------------------------------------------------------
    emit_setup(2, "IndexTTS-2.5 Environment", 30, "Cloning IndexTTS-2.5 and syncing .venv...")
    log("Phase 2/4: Setting up IndexTTS-2.5 isolated environment & dependencies...")
    if not os.path.isdir(os.path.join(INDEX_TTS_DIR, ".git")):
        run_streamed(["rm", "-rf", INDEX_TTS_DIR])
        run_streamed(["git", "clone", "https://github.com/index-tts/index-tts.git", INDEX_TTS_DIR])
    run_streamed(["uv", "sync"], cwd=INDEX_TTS_DIR)

    emit_setup(2, "IndexTTS-2.5 Environment", 45, "Installing Demucs, Gemini, Whisper...")
    run_streamed([
        "uv", "pip", "install", "--python", VENV_PYTHON,
        "demucs", "google-genai", "pydantic", "pydub",
        "huggingface_hub[cli]", "openai-whisper",
        "opencv-python>=4.10.0.84", "numpy==2.2.6",
        "fastapi", "uvicorn[standard]", "python-multipart",
        "sqlalchemy>=2.0.0", "bcrypt>=4.1.0", "PyJWT>=2.8.0",
    ])
    emit_setup(2, "IndexTTS-2.5 Environment", 55, "Python environment synced.")

    # ------------------------------------------------------------------
    # Phase 3/4: Downloading Model Checkpoints
    # ------------------------------------------------------------------
    emit_setup(3, "Model Checkpoints", 60, "Downloading IndexTeam/IndexTTS-2.5 checkpoints...")
    log("Phase 3/4: Downloading IndexTTS-2.5 model checkpoints...")
    ckpt_dir = os.path.join(INDEX_TTS_DIR, "checkpoints")
    run_streamed([HF_BIN, "download", "IndexTeam/IndexTTS-2.5", "--local-dir", ckpt_dir])
    emit_setup(3, "Model Checkpoints", 75, "IndexTTS-2.5 checkpoints downloaded.")

    # ------------------------------------------------------------------
    # Phase 4/4: Compile BigVGAN CUDA & Pre-Warm Auxiliary Models
    # ------------------------------------------------------------------
    emit_setup(4, "Compile & Pre-Warm", 80, "Initializing IndexTTS2, BigVGAN CUDA, htdemucs, Whisper...")
    log("Phase 4/4: Compiling BigVGAN CUDA kernel and pre-warming auxiliary models...")
    prewarm_code = """import inspect
import os
import shutil
import sys
import torch

sys.path.append("/content/index-tts")

hf_cache = "/content/index-tts/checkpoints/hf_cache"
if os.path.isdir(hf_cache):
    for entry in os.listdir(hf_cache):
        sub = os.path.join(hf_cache, entry)
        if not os.path.isdir(sub):
            continue
        has_weights = any(
            fn.endswith((".safetensors", ".bin", ".pth", ".pt"))
            for _, _, files in os.walk(sub)
            for fn in files
        )
        if not has_weights:
            print(f" -> Cleaning partial HF cache directory: {sub}", flush=True)
            shutil.rmtree(sub, ignore_errors=True)

print(" -> [1/3] Initializing IndexTTS2 (w2v-bert-2.0, MaskGCT, CAMPPlus, BigVGAN CUDA, En TextNormalizer)...", flush=True)
# Skip unused Chinese zh_normalizer FST compilation when wetext is imported
try:
    import wetext
    if hasattr(wetext, "Normalizer"):
        _orig_init = wetext.Normalizer.__init__
        def _en_only_init(self, *args, **kwargs):
            if kwargs.get("lang") == "zh":
                return
            return _orig_init(self, *args, **kwargs)
        wetext.Normalizer.__init__ = _en_only_init
except Exception:
    pass

from indextts.infer_v2_5 import IndexTTS2

init_params = inspect.signature(IndexTTS2.__init__).parameters
tts_kwargs = {
    "cfg_path": "/content/index-tts/checkpoints/config.yaml",
    "model_dir": "/content/index-tts/checkpoints",
}
if "use_fp16" in init_params:
    tts_kwargs["use_fp16"] = torch.cuda.is_available()
if "use_bf16" in init_params:
    tts_kwargs["use_bf16"] = torch.cuda.is_bf16_supported()

tts = IndexTTS2(**tts_kwargs)
del tts
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(" -> [2/3] Downloading Demucs (htdemucs)...", flush=True)
from demucs.pretrained import get_model
_dem = get_model("htdemucs")
del _dem

print(" -> [3/3] Downloading Whisper (turbo)...", flush=True)
import whisper
_device = "cuda" if torch.cuda.is_available() else "cpu"
_w = whisper.load_model("turbo", device=_device)
del _w
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(f" -> GPU Ready: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
"""
    prewarm_path = Path("/tmp/prewarm_models_studio.py")
    prewarm_path.write_text(prewarm_code, encoding="utf-8")
    run_streamed([VENV_PYTHON, "-u", str(prewarm_path)])

    emit_setup(4, "Complete", 100, "All AI models and CUDA kernels are ready.")
    log("Setup complete! All essential AI modules are ready on local disk.")


if __name__ == "__main__":
    main()
