import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = ROOT / "colab-worker" / "server.py"
WORKER_SERVER_PY = ROOT / "colab-worker" / "worker_server.py"
NB_PATH = ROOT / "colab-worker" / "index_tts2_worker.ipynb"
MAIN_NB_PATH = ROOT / "main_colab.ipynb"
MODAL_PATH = ROOT / "frontend" / "src" / "components" / "colab-setup-modal.tsx"

server_bytes = SERVER_PY.read_bytes()
WORKER_SERVER_PY.write_bytes(server_bytes)
b64_worker = base64.b64encode(server_bytes).decode("ascii")

CELL_1 = f'''# Cell 1 — Complete Setup, All Weights, Worker Write & Pre-Flight GPU Verification
import base64 as _b64
import os
import subprocess
from pathlib import Path

def run(cmd: str, check: bool = True):
    print(f"$ {{cmd}}", flush=True)
    res = subprocess.run(["bash", "-lc", cmd], check=False)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {{res.returncode}}): {{cmd}}")
    return res

# 1. Verify GPU availability
gpu_check = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    capture_output=True,
    text=True,
)
if gpu_check.returncode == 0 and gpu_check.stdout.strip():
    print(f"GPU detected: {{gpu_check.stdout.strip()}}", flush=True)
else:
    print("WARNING: No CUDA GPU detected! Go to Runtime -> Change runtime type -> T4 GPU.", flush=True)

# 2. System packages & uv
run("apt-get update -qq && apt-get install -y -qq ffmpeg ninja-build curl psmisc")
if not Path("/root/.local/bin/uv").exists():
    run("curl -LsSf https://astral.sh/uv/install.sh | sh")
os.environ["PATH"] = "/root/.local/bin:" + os.environ["PATH"]

# 3. Clone IndexTTS & sync venv (idempotent)
if not Path("/content/index-tts/.git").exists():
    run("git clone https://github.com/index-tts/index-tts.git /content/index-tts")
run("cd /content/index-tts && uv sync --all-extras")

# 4. Install FastAPI worker deps via uv pip
venv_py = "/content/index-tts/.venv/bin/python"
run(f"uv pip install --python {{venv_py}} fastapi uvicorn python-multipart huggingface_hub")

# Optional GPU stem separation (without touching IndexTTS pinned torch/torchaudio)
demucs_res = run(
    f"uv pip install --python {{venv_py}} --no-deps demucs && "
    f"uv pip install --python {{venv_py}} dora-search einops julius openunmix treetable",
    check=False,
)
if demucs_res.returncode != 0:
    print("NOTE: Optional demucs install skipped; worker will use fast audio path.", flush=True)

# 5. Download IndexTTS checkpoints
ckpt_dir = Path("/content/index-tts/checkpoints")
if not (ckpt_dir / "config.yaml").is_file():
    dl_script = """
from huggingface_hub import HfApi, snapshot_download

api = HfApi()
repo_id = next(
    (r for r in ("IndexTeam/IndexTTS-2.5", "IndexTeam/IndexTTS-2") if api.repo_exists(r)),
    None,
)
assert repo_id, "No valid IndexTTS checkpoint repo found on HuggingFace"
print(f"Downloading checkpoints from {{repo_id}}...", flush=True)
snapshot_download(repo_id=repo_id, local_dir="/content/index-tts/checkpoints")
print("Checkpoint download complete.", flush=True)
"""
    subprocess.run([venv_py, "-c", dl_script], check=True)
else:
    print("Checkpoints already present — skipping download.", flush=True)

# 6. Download example reference voices
subprocess.run(
    [
        venv_py,
        "-c",
        "from indextts.utils.examples_downloader import ensure_examples_available\\nensure_examples_available()",
    ],
    cwd="/content/index-tts",
    check=False,
)

# 7. Install cloudflared if missing
if not Path("/usr/local/bin/cloudflared").exists():
    run(
        "curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
        "-o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared"
    )

# 8. Write /content/worker_server.py (synced directly from colab-worker/worker_server.py)
Path("/content/worker_server.py").write_bytes(_b64.b64decode("{b64_worker}"))
print("Wrote /content/worker_server.py cleanly.", flush=True)

# 9. Pre-download secondary HuggingFace weights & run 1-line pre-flight GPU smoke test
preflight_script = """
import gc
import os
import sys
from pathlib import Path
import torch

sys.path.insert(0, "/content")
sys.path.insert(0, "/content/index-tts")

try:
    from transformers import AutoModel, SeamlessM4TFeatureExtractor
    print("Pre-caching facebook/w2v-bert-2.0...", flush=True)
    SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    AutoModel.from_pretrained("facebook/w2v-bert-2.0")
except Exception as exc:
    print(f"Secondary HF pre-cache note: {{exc}}", flush=True)

try:
    from demucs.pretrained import get_model
    print("Pre-caching htdemucs...", flush=True)
    get_model("htdemucs")
except Exception as exc:
    print(f"Demucs pre-cache note: {{exc}}", flush=True)

import worker_server
engine = worker_server._ensure_tts_loaded()
smoke_out = Path("/tmp/preflight_smoke.wav")
smoke_out.unlink(missing_ok=True)
default_ref = Path(os.environ.get("INDEXTTS_DEFAULT_REF", "/content/index-tts/examples/voice_01.wav"))
worker_server._run_tts_infer(engine, default_ref, "Pre-flight GPU verification complete.", smoke_out, "EN", 0.5, 1.0)
assert smoke_out.is_file() and smoke_out.stat().st_size > 1000, "Pre-flight smoke WAV missing or too small"
print(f"Pre-flight smoke synthesis passed ({{smoke_out.stat().st_size}} bytes).", flush=True)
smoke_out.unlink(missing_ok=True)

worker_server._TTS_ENGINE = None
del engine
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("GPU memory released cleanly.", flush=True)
"""
env = os.environ.copy()
env["INDEXTTS_CKPT_DIR"] = "/content/index-tts/checkpoints"
env["INDEXTTS_DEFAULT_REF"] = "/content/index-tts/examples/voice_01.wav"
env["PYTHONPATH"] = "/content/index-tts:/content"
subprocess.run([venv_py, "-c", preflight_script], env=env, check=True)

print("\\nCell 1 complete — all weights cached & verified. Now run Cell 2 to start the worker & tunnel.", flush=True)
'''

CELL_2 = '''# Cell 2 — Fast Worker Start / Restart & Cloudflare Tunnel Only
import json
import os
import re
import secrets
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

WORKER_SERVER_PATH = Path("/content/worker_server.py")
WORKER_LOG = Path("/content/worker.log")
CF_LOG = Path("/content/cloudflared.log")
VENV_PYTHON = Path("/content/index-tts/.venv/bin/python")
PORT = 8001

if not WORKER_SERVER_PATH.is_file():
    raise FileNotFoundError("Missing /content/worker_server.py. Run Cell 1 first.")
if not VENV_PYTHON.is_file():
    raise FileNotFoundError("Missing /content/index-tts/.venv/bin/python. Run Cell 1 first.")

def _tail(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return "(log not found)"
    return "\\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])

# 1. Stop any leftover uvicorn/cloudflared processes from previous runs
subprocess.run(
    [
        "bash",
        "-lc",
        f"pkill -f 'uvicorn worker_server:app' || true; "
        f"pkill -f 'cloudflared tunnel' || true; "
        f"fuser -k {PORT}/tcp >/dev/null 2>&1 || true",
    ],
    check=False,
)
time.sleep(1.5)

# 2. Fresh token & env for this session
token = secrets.token_urlsafe(24)
env = os.environ.copy()
env["WORKER_TOKEN"] = token
env["INDEXTTS_CKPT_DIR"] = env.get("INDEXTTS_CKPT_DIR", "/content/index-tts/checkpoints")
env["INDEXTTS_DEFAULT_REF"] = env.get("INDEXTTS_DEFAULT_REF", "/content/index-tts/examples/voice_01.wav")
env["INDEXTTS_PRELOAD"] = "1"
env["PYTHONPATH"] = "/content/index-tts"

# 3. Start Uvicorn in its own process group
WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
worker_fh = WORKER_LOG.open("w", encoding="utf-8")
worker_proc = subprocess.Popen(
    [str(VENV_PYTHON), "-m", "uvicorn", "worker_server:app", "--host", "127.0.0.1", "--port", str(PORT)],
    cwd="/content",
    env=env,
    stdout=worker_fh,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)

# 4. Wait for local /health (weights already cached in Cell 1)
print("Starting worker and waiting for /health...", flush=True)
timeout_sec = 600.0
start_ts = time.monotonic()
last_log_ts = 0.0
ready = False

while time.monotonic() - start_ts < timeout_sec:
    if worker_proc.poll() is not None:
        worker_fh.flush()
        raise RuntimeError(f"Worker exited early (code {worker_proc.returncode}).\\n{_tail(WORKER_LOG)}")
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/health",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "ai-dub-colab-worker/1.0"},
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("load_error"):
                    raise RuntimeError(f"Model load error: {payload['load_error']}")
                if payload.get("ready"):
                    ready = True
                    print(f"Worker ready ({payload.get('engine')} on {payload.get('gpu')}).", flush=True)
                    break
    except RuntimeError:
        raise
    except Exception:
        pass

    now = time.monotonic()
    if now - last_log_ts >= 20:
        print(f"Still loading worker ({int(now - start_ts)}s elapsed)...", flush=True)
        last_log_ts = now
    time.sleep(1.5)

if not ready:
    worker_fh.flush()
    raise RuntimeError(f"Timed out waiting for local worker.\\n{_tail(WORKER_LOG)}")

def _launch_cloudflared(protocol: str | None = None):
    if protocol:
        subprocess.run(["bash", "-lc", "pkill -f 'cloudflared tunnel' || true"], check=False)
        time.sleep(1.0)
    cmd = ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"]
    if protocol:
        cmd.extend(["--protocol", protocol])
    fh = CF_LOG.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    url = None
    for _ in range(90):
        if proc.poll() is not None:
            fh.flush()
            raise RuntimeError(f"cloudflared exited early.\\n{_tail(CF_LOG)}")
        content = CF_LOG.read_text(encoding="utf-8", errors="replace") if CF_LOG.is_file() else ""
        match = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", content)
        if match:
            url = match.group(0)
            break
        time.sleep(0.5)
    if not url:
        fh.flush()
        raise RuntimeError(f"Failed to capture trycloudflare.com URL.\\n{_tail(CF_LOG)}")
    return proc, url

def _verify_public_health(url: str) -> tuple[bool, str]:
    last_err = "unknown error"
    for _ in range(35):
        try:
            req = urllib.request.Request(
                f"{url}/health",
                headers={"Authorization": f"Bearer {token}", "User-Agent": "ai-dub-colab-worker/1.0"},
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                if resp.status == 200:
                    return True, ""
                last_err = f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}: {exc.reason}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    return False, last_err

# 5. Start Cloudflare tunnel with --protocol http2 first (fallback to quic) & verify 200 OK
cf_proc, public_url = _launch_cloudflared(protocol="http2")
verified, last_err = _verify_public_health(public_url)
if not verified:
    print(f"HTTP/2 tunnel check failed ({last_err}) — retrying with --protocol quic...", flush=True)
    cf_proc, public_url = _launch_cloudflared(protocol="quic")
    verified, last_err = _verify_public_health(public_url)

if not verified:
    raise RuntimeError(f"Public tunnel did not pass /health ({last_err}).\\n{_tail(CF_LOG)}")

print("\\n" + "=" * 60)
print(f"Cloud GPU URL: {public_url}")
print(f"Access Token:  {token}")
print("Status:        LIVE & VERIFIED (200 OK)")
print("=" * 60)
'''

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
        "accelerator": "GPU",
    },
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AI Audio Studio — Google Colab GPU Worker (2-Cell Setup)\n",
                "1. Open this notebook in Google Colab and switch to **Runtime -> Change runtime type -> T4 GPU**.\n",
                "2. Run **Cell 1** once per Colab runtime to install dependencies, download all weights, write `/content/worker_server.py`, and run a pre-flight GPU smoke test.\n",
                "3. Run **Cell 2** to start (or restart) the worker and Cloudflare tunnel, then paste the URL & token into **Settings** and click **Test Connection**.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in CELL_1.splitlines()],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Cell 2 — Fast Worker Start / Restart & Cloudflare Tunnel\n",
                "Safe to re-run anytime. Starts `worker_server:app` using the cached weights from Cell 1, opens `cloudflared`, and verifies `200 OK`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in CELL_2.splitlines()],
        },
    ],
}

NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")

main_nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": nb["metadata"],
    "cells": [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in CELL_1.splitlines()],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in CELL_2.splitlines()],
        },
    ],
}
MAIN_NB_PATH.write_text(json.dumps(main_nb, indent=2), encoding="utf-8")

modal_src = MODAL_PATH.read_text(encoding="utf-8")
modal_src = re.sub(
    r"const COLAB_CELL_1 = .*?;\n\nconst COLAB_CELL_2 = .*?;\n\nexport function ColabSetupActions",
    lambda _m: f"const COLAB_CELL_1 = {json.dumps(CELL_1)};\n\nconst COLAB_CELL_2 = {json.dumps(CELL_2)};\n\nexport function ColabSetupActions",
    modal_src,
    flags=re.DOTALL,
)
MODAL_PATH.write_text(modal_src, encoding="utf-8")
print("Synced colab-worker/worker_server.py, index_tts2_worker.ipynb, main_colab.ipynb, and colab-setup-modal.tsx successfully.")
