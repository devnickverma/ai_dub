# AI Audio & Video Dubbing Studio

A multi-user, Bring-Your-Own-Key (BYOK) **AI Audio & Video Dubbing Studio** built with **Next.js**, **FastAPI**, **SQLAlchemy**, and **Neon Postgres / SQLite**, designed around a monochrome and slate-blue glassmorphic workspace.

---

## Core Features

### 1. Direct Authentication & Encrypted BYOK Vault
- **Custom Email & Password Auth (`/login`, `/register`):** Register and sign in directly with `HttpOnly` JWT session cookies (`bcrypt` password hashing, Confirm Password validation, password visibility toggles, and live password strength indicator).
- **AES-256-GCM BYOK Key Vault (`/settings`):** Encrypts your Gemini and Deepgram API keys at rest on the backend and never exposes plaintext keys back to the browser.
- **Usage Telemetry (`/usage`):** Tracks API requests, character/duration volume, and success/failure logs per provider.

### 2. Unified Project Library & Background Queue (`/library`)
- **Single-Concurrency FIFO Queue:** Coordinates PDF narration and video dubbing jobs cleanly without resource contention.
- **Live Progress & Controls:** Displays `Pending (Queue #N)`, real-time progress bars, 1-second ETA countdowns, `Stop Generation` / `Cancel`, status & type filters (`All`, `Active / Pending`, `Completed`, `Stopped / Failed`), upload timestamps, and a **Confirm Delete** modal.

### 3. PDF Video Narration Studio (`/studio/pdf`)
- **Zero-Skip Default Narration:** Converts books, reports, notes, and manga/comic scans into narrated `1280x720` MP4 videos.
- **Pipelined Page-by-Page Execution:** Streams pages through `Stage 1 (Gemini Vision/Text Script) -> Stage 2 (Deepgram Flux TTS) -> Stage 3 (FFmpeg Clip Build)` via `asyncio.Queue` with short-lived DB sessions.
- **Optional 2-Line Synced Subtitles:** Burns clean 2-line ASS captions directly into the rendered MP4 without duplicate browser overlays.
- **Clean Studio Workflow:** Displays only draft/ungenerated PDFs as single-column timestamped rows (completed outputs live in `/library`), with automatic duplicate upload renaming (`part_01 (1)`, `part_01 (2)`).
- **Line-by-Line Editor (`/studio/pdf/[projectId]/edit`):** Edit scripts per page and rebuild the final MP4.

### 4. Video Dubbing Studio (`/studio/video`)
- **Deepgram & Colab GPU Engines:** Choose **Deepgram** (English neural voices with fast vocal ducking) or **Colab GPU** (`IndexTTS-2.5` for multilingual voice cloning in `EN`, `ZH`, `JA`, `ES`, `AR`).
- **Custom Time-Frame Trimming:** Select **Full Video** or **Custom Time Frame** using native numeric `Min : Sec` spin-box inputs to dub an exact slice.
- **Voice & Engine Showcase:** Preview curated Deepgram voices directly inside the studio via cached audio demos (`/api/voices/catalog`, `/api/voices/demo/...`).
- **Optional 2-Line Subtitles & Segment Editor (`/studio/video/[projectId]/edit`):** Burn 2-line ASS captions into the dubbed MP4 and tweak individual diarized speaker segments.

### 5. Optional Google Colab GPU Worker (`ai_dub_launcher.ipynb`)
- **Synced 2-Cell Colab Flow:** Use [ai_dub_launcher.ipynb](ai_dub_launcher.ipynb) or the in-app **Google Colab GPU Setup** modal (`Copy Cell 1`, `Copy Cell 2`, `Download .ipynb`).
- **Zero Google Drive Dependency:** Cell 1 verifies the T4 GPU, installs `uv` + `index-tts` + `cloudflared`, and downloads checkpoints. Cell 2 embeds `worker_server.py`, waits up to 600s for cold model loading, starts a Cloudflare Quick Tunnel, and verifies `200 OK` before printing your URL and token for `/settings`.

---

## Screenshots

### Landing, Login & Registration
| Landing Page | Login | Register |
| :---: | :---: | :---: |
| ![Landing](docs/screenshots/01-landing.png) | ![Login](docs/screenshots/02-login.png) | ![Register](docs/screenshots/03-register.png) |

### Workspace, Library & Studios
| Dashboard | Project Library & Queue |
| :---: | :---: |
| ![Dashboard](docs/screenshots/04-dashboard.png) | ![Library](docs/screenshots/05-library.png) |

| PDF Narration Studio | Video Dubbing Studio |
| :---: | :---: |
| ![PDF Studio](docs/screenshots/06-pdf-studio.png) | ![Video Studio](docs/screenshots/07-video-studio.png) |

| API Keys & Colab Setup |
| :---: |
| ![Settings](docs/screenshots/08-settings.png) |

---

## Architecture Overview

```text
ai_dub/
├── backend/                  # FastAPI + SQLAlchemy 2.0 + Alembic API
│   ├── app/
│   │   ├── api/              # auth, health, integrations, pdf, projects, usage, video, voices
│   │   ├── core/             # config, database (pool_pre_ping + pool_recycle), crypto, security, ssrf
│   │   ├── models/           # SQLAlchemy ORM entities
│   │   ├── schemas/          # Pydantic request/response schemas
│   │   └── services/         # gemini, deepgram, colab_worker, dubbing, separation, subtitle, video, job_queue
│   └── tests/                # Pytest suite
├── frontend/                 # Next.js (App Router, TypeScript) + Tailwind CSS v4
│   └── src/
│       ├── app/              # /, /login, /register, /dashboard, /library, /studio/*, /settings, /usage
│       └── components/       # AppShell, AuthProvider, ColabSetupActions, ConfirmDeleteModal, PdfCanvasViewer
├── colab-worker/             # Self-contained FastAPI IndexTTS-2.5 worker + synced 2-cell notebook
├── ai_dub_launcher.ipynb     # Root 2-cell Google Colab T4 GPU launcher
└── docs/screenshots/         # Current UI captures
```

---

## Local Setup

### Prerequisites
- Python 3.10+
- Node.js 20+
- `ffmpeg` and `ffprobe` on `PATH`

### 1. Backend (`backend/`)
```bash
cd backend
cp .env.example .env
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (`frontend/`)
```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## Verification & Testing

Run the backend test suite:
```bash
pytest backend/tests -q
```

Run the frontend typecheck and production build:
```bash
cd frontend
npx tsc --noEmit
npm run build
```
