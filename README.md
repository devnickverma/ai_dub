# AI Audio & Video Dubbing Studio

A multi-user, Bring-Your-Own-Key (BYOK) **AI Audio & Video Dubbing Studio** built with **Next.js**, **FastAPI**, **SQLAlchemy**, and **Neon Postgres / SQLite WAL**, featuring a frosted glassmorphic workspace.

---

## Core Features

### 1. Direct Authentication & Encrypted BYOK Vault
- **Custom Email & Password Auth (`/login`, `/register`):** Register and sign in directly with `HttpOnly` JWT session cookies (`bcrypt` password hashing). Authenticated users visiting `/` are routed straight to `/dashboard`.
- **AES-256-GCM BYOK Key Vault (`/settings`):** Encrypts your Gemini and Deepgram API keys at rest on the backend with strict non-empty validation and test-before-save verification for Colab GPU connections.
- **Usage Telemetry (`/usage`):** Tracks API requests, character/duration volume, and processing history by provider.

### 2. Project Library & Media Preview Gallery (`/library`)
- **Single-Concurrency FIFO Queue:** Coordinates PDF narration and video dubbing jobs cleanly without resource contention.
- **Media Preview Gallery:** Click any ready card to open `MediaPreviewModal` with video playback, `Prev`/`Next` gallery navigation, MP4 download, and `Edit Lines` / `Edit / Regenerate` routing to `/studio/pdf?project=<id>` or `/studio/video?project=<id>`.
- **Live Progress & Controls:** Displays `Pending (Queue #N)`, real-time progress bars, 1-second ETA countdowns, `Stop Generation` / `Cancel`, completed timestamps, rename, and delete modals.

### 3. PDF Video Narration Studio (`/studio/pdf`)
- **Compact Horizontal Single-Screen Setup:** Clean 3-column layout (`Page Range`, `Style & Quality`, `Voice & Pacing`) with zero duplicate audition panels.
- **Aspect-Aware 2–4 FPS Rendering:** Automatically frames portrait (`1080x1620` locally / `720x1080` constrained) or landscape (`1920x1080` / `1280x720`) pages with `-preset superfast` and `-crf 18`.
- **Deepgram Aura-2 & Flux Expressive Voices:** 32 verified Aura-2 voices (`aura-2-thalia-en` default) plus Flux Expressive (`-2` to `+2`) support and persistent SHA-256 script/audio/clip caching.
- **Line-by-Line Editor (`/studio/pdf/[projectId]/edit`):** Edit scripts per page and rebuild the final MP4.

### 4. Video Dubbing & Subtitle Studio (`/studio/video`)
- **Google Colab GPU Voice Cloning (`IndexTTS-2.5`):** Zero-shot multilingual cloning in `EN`, `ZH`, `JA`, `ES`, and `AR` via the strict 2-cell `colab-worker/index_tts2_worker.ipynb` launcher.
- **Automatic Sidechain Ducking & Tight Timing Sync:** Trims lead/trail TTS silence (`-40dB` + `10ms` fades), fits overruns (`atempo <= 1.30x`), normalizes dialogue (`loudnorm=I=-14:TP=-1.5:LRA=11`), and ducks the separated instrumental stem via `sidechaincompress` (`amix=inputs=2:duration=first:normalize=0`).
- **Transcribe & Subtitles (Deepgram Nova-3):** Extract diarized transcripts directly from uploaded videos and download `.srt`, `.vtt`, or `.txt` files without running Colab GPU.

### 5. Text to Speech Studio (`/studio/tts`)
- **Voice Model Switcher:** Switch seamlessly between **Aura-2 Fast Studio** (32 verified English voices) and **Flux Expressive** (12 voices across `-2` Calm to `+2` Animated).
- **Precision Speed & Format Controls:** Symmetric `0.70x–1.30x` speed slider with `0.85x`, `1.00x`, and `1.15x` presets, `MP3` / `WAV` export, and inline playback.

### 6. Speech to Text Studio (`/studio/stt`)
- **Deepgram Nova-3 Workbench:** Upload `.mp3`, `.wav`, `.m4a`, `.mp4`, or `.webm` with language selection and speaker diarization.
- **5 Export Formats + Live Demo Previews:** `Timestamped (.txt)`, `Plain Text (.txt)`, `SubRip (.srt)`, `WebVTT (.vtt)`, and `Structured JSON (.json)` alongside a scrollable Utterance Timeline.

### 7. Voice Demos Lab (`/studio/voices`)
- **Zero-API Static Auditioning:** Audition all 32 Aura-2 voices (`0.85x Calm`, `1.00x Natural`, `1.15x Lively`) and 20 Flux Expressivity clips (`-2` to `+2`) with independent `Play` / `Stop` toggles.

### 8. Google Colab 2-Cell Setup (`colab-worker/index_tts2_worker.ipynb`)
- **Cell 1 (Complete Setup & Pre-Flight GPU Verification):** Verifies T4 GPU, installs dependencies, downloads IndexTTS checkpoints + secondary HuggingFace/Demucs weights, writes `/content/worker_server.py`, and runs a 1-line smoke synthesis test before releasing GPU memory.
- **Cell 2 (Fast Worker Start & Cloudflare Tunnel):** Starts `uvicorn worker_server:app` from cached weights, opens `cloudflared` (with explicit `User-Agent` and automatic `--protocol http2` fallback), verifies `200 OK` on `/health`, and prints your URL + token for `/settings`.

---

## Screenshots

| Landing Page | Login | Register |
| :---: | :---: | :---: |
| ![Landing](docs/screenshots/01-landing.png) | ![Login](docs/screenshots/02-login.png) | ![Register](docs/screenshots/03-register.png) |

| Dashboard | Project Library & Queue | PDF Narration Studio |
| :---: | :---: | :---: |
| ![Dashboard](docs/screenshots/04-dashboard.png) | ![Library](docs/screenshots/05-library.png) | ![PDF Studio](docs/screenshots/06-pdf-studio.png) |

| Video Dubbing Studio | API Keys & Colab Setup |
| :---: | :---: |
| ![Video Studio](docs/screenshots/07-video-studio.png) | ![Settings](docs/screenshots/08-settings.png) |

---

## Architecture Overview

```text
ai_dub/
├── backend/                  # FastAPI + SQLAlchemy 2.0 + Alembic API
│   ├── app/
│   │   ├── api/              # audio, auth, health, integrations, pdf, projects, usage, video, voices
│   │   ├── core/             # config, database (SQLite WAL / Postgres pool), crypto, security, ssrf
│   │   ├── models/           # SQLAlchemy ORM entities
│   │   ├── schemas/          # Pydantic request/response schemas
│   │   └── services/         # gemini, deepgram, colab_worker, dubbing, separation, subtitle, video, job_queue
│   ├── scripts/              # generate_voice_samples.py
│   └── tests/                # Pytest suite (51 tests)
├── frontend/                 # Next.js (App Router, TypeScript) + Tailwind CSS v4
│   ├── public/
│   │   ├── brand/            # Static ai-dub-logo.png
│   │   └── voice-samples/    # 32 Aura-2 + 12 Flux + 20 Flux Expressivity MP3 demos
│   └── src/
│       ├── app/              # /, /login, /register, /dashboard, /library, /studio/{pdf,video,tts,stt,voices}, /settings, /usage
│       └── components/       # AppShell, AuthProvider, ColabSetupActions, MediaPreviewModal, VoicePreviewProvider
├── colab-worker/             # server.py, worker_server.py, index_tts2_worker.ipynb, sync_colab_notebook.py
└── docs/screenshots/         # UI captures
```

---

## Local Setup & Run Commands

### Prerequisites
- Python 3.10+
- Node.js 20+
- `ffmpeg` and `ffprobe` on `PATH`

### Standard Run (Neon Postgres + `LOCAL_DEMO_QUALITY=1`)
```bash
# Backend
cd backend
LOCAL_DEMO_QUALITY=1 python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Frontend (new terminal)
cd frontend
npm run dev
```

### Offline / Local SQLite WAL Demo Mode
```bash
# Backend (binds directly to local SQLite WAL without Neon DNS)
cd backend
DEMO_LOCAL_MODE=1 USE_LOCAL_SQLITE=1 python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Frontend (new terminal)
cd frontend
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## Verification & Testing

```bash
# Backend suite
pytest backend/tests -q

# Frontend typecheck & production build
cd frontend
npx tsc --noEmit
npm run build
```
