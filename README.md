# AI Dub — Full-Stack AI Video Dubbing & PDF Narration Studio

A multi-user, Bring-Your-Own-Key (BYOK) **AI Dub** studio for multilingual video dubbing, PDF video narration, Text-to-Speech, and Speech-to-Text, built with **Next.js 16.5**, **FastAPI**, **SQLAlchemy 2.0**, and **Neon Postgres / SQLite WAL**.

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
- **Google Colab GPU Voice Cloning (`IndexTTS-2.5` Direct Reference Flow):** Zero-shot multilingual cloning in `EN`, `ZH`, `JA`, `ES`, and `AR` via the strict 2-cell `colab-worker/index_tts2_worker.ipynb` (or root `main_colab.ipynb`) launcher with `USE_DEEPGRAM_SEED_AUDIO=false` (`IndexTTS-2.5` synthesizes directly from extracted source vocals / Colab fallback pool without Deepgram audio-seed uploads).
- **Persistent Voice Identity & Emotion Decoupling:** SQLite character timeline and voice registry (`voice_registry_service.py`) paired with `Gemini` adaptation/emotion direction (`emo_audio` + `emo_alpha` + `emo_text`), `Deepgram` ASR/diarization, and `FFmpeg` timing/atempo sync.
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

| Landing Page | Studio Dashboard | Project Library & Queue |
| :---: | :---: | :---: |
| ![Landing](docs/screenshots/01-landing.png) | ![Dashboard](docs/screenshots/04-dashboard.png) | ![Library](docs/screenshots/05-library.png) |

| PDF Narration Studio | Video Dubbing Studio | Text-to-Speech Studio |
| :---: | :---: | :---: |
| ![PDF Studio](docs/screenshots/06-pdf-studio.png) | ![Video Studio](docs/screenshots/07-video-studio.png) | ![TTS Studio](docs/screenshots/08-tts-studio.png) |

| Speech-to-Text Studio | Voice Demos Lab | API Keys & Colab Setup |
| :---: | :---: | :---: |
| ![STT Studio](docs/screenshots/09-stt-studio.png) | ![Voice Demos](docs/screenshots/10-voices.png) | ![Settings](docs/screenshots/11-settings.png) |

| Sign-In | Registration |
| :---: | :---: |
| ![Login](docs/screenshots/02-login.png) | ![Register](docs/screenshots/03-register.png) |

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
│   └── tests/                # Pytest suite (65 tests)
├── frontend/                 # Next.js 16.5 (App Router, TypeScript) + Tailwind CSS v4
│   ├── public/
│   │   ├── brand/            # Static ai-dub-logo.png
│   │   └── voice-samples/    # 32 Aura-2 + 12 Flux + 20 Flux Expressivity MP3 demos
│   └── src/
│       ├── app/              # 16 App Router pages (/, /login, /register, /dashboard, /library, /studio/*, /settings, /usage)
│       └── components/       # AppShell, AuthProvider, ColabSetupActions, MediaPreviewModal, VoicePreviewProvider
├── colab-worker/             # server.py, worker_server.py, index_tts2_worker.ipynb, sync_colab_notebook.py
└── docs/screenshots/         # Fresh 1440x900 UI captures
```

---

## Local Setup & Run Commands ("Drop in `.env` and Run")

### Prerequisites
- Python 3.11+
- Node.js 20+
- `ffmpeg` and `ffprobe` on `PATH`

### 1. Copy Environment Templates
```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env.local
```
Fill in `DATABASE_URL` (or set `DEMO_LOCAL_MODE=1` and `USE_LOCAL_SQLITE=1` for instant local SQLite WAL), `JWT_SECRET`, and `MASTER_ENCRYPTION_KEY` in `backend/.env`. No manual SQL migration is required because `ensure_schema_columns()` synchronizes missing ORM columns automatically at startup.

### 2. Standard Run (Neon Postgres + `LOCAL_DEMO_QUALITY=1`)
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

## Verification, Upgrades & Known Caveats

### Recent Upgrades Completed (`dev`)
- **Steps 1–4 Offline Gates:** Speaker embedding verification, emotion direction (`emo_audio` + `emo_alpha` + `emo_text`), voice registry deduplication, and non-overlapping round-trip audit utilities (`backend/tests/test_voice_registry_and_decoupling.py`).
- **English-Pinned Batch ASR:** Automated per-segment FFmpeg slicing and Deepgram ASR matching against `adapted_text`.
- **v7 Live 120s Run Summary (`part_02.mp4`, `0:00`–`2:00`, `USE_DEEPGRAM_SEED_AUDIO=false`):**
  - Dubbing wall-clock: `6m 59s` (`0` HTTP 500s, `0` Deepgram seed ref uploads, `3` unique characters minted, `29/29` non-neutral emotion cues).
  - Round-trip audit (`0m 21s`): `ok=24`, `drifted=5`, `missing_cue=0`, `low_energy=0`.
  - English-pinned batch ASR (`0m 31s`): `matched=22`, `mismatched=7`, `blank_or_skipped=0` (`avg_sim=0.821`).

### Known Caveats
- **Colab GPU Worker Stopped:** The live `trycloudflare.com` Colab worker is currently offline. Start Cell 2 in Colab and update `/settings` before testing live GPU dubbing.
- **Coarse Fallback Speaker Clustering:** Without an ONNX speaker-embedding model (`fallback_non_onnx`, 40-D acoustic features), speaker clustering can still be coarse and occasionally assign female-bucket labels/seeds to male-cast anime scenes.
- **Minor ASR Mismatches:** Short cues and proper nouns (e.g., anime character/technique names) can cause minor transcription mismatches in batch ASR checks.

### Manual Pre-Commit Checklist (Before Merging `dev` into `main`)
- [ ] Start local backend + frontend and verify `/login`, `/dashboard`, `/library`, `/studio/pdf`, `/studio/video`, and `/settings` load cleanly with `/brand/ai-dub-logo.png`.
- [ ] Confirm `Download .ipynb` in the Colab Setup modal (`/api/worker/notebook`) downloads `index_tts2_worker.ipynb` (`200 OK`).
- [ ] Manually inspect `output/verify_20261231_v7/part_02_120s_dubbed.mp4` audio/subtitle sync and speaker consistency.
- [ ] Run a fresh PDF narration smoke check in `/studio/pdf` and confirm progress, ETA, and playback.
- [ ] Re-verify `git status --short` has zero `.env`, `.ai_dub_jwt_secret`, `*.db`, or `output/` media files staged before committing.

```bash
# Backend suite
pytest backend/tests -q

# Frontend typecheck & production build
cd frontend
npx tsc --noEmit
npm run build
```
