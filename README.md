# AI Video Dubbing Studio

An interactive, GPU-accelerated AI video dubbing pipeline with a FastAPI + Tailwind CSS web studio UI, Google Drive media library integration, and a 5-cell Google Colab launcher served via Colab's native `proxyPort(8000)`.

![Studio Dashboard](screenshots/studio-dashboard.png)

![Live Pipeline Logs & Timings](screenshots/studio-pipeline-logs.png)

## Key Features

- **Vocal & BGM Separation:** Separates dialogue vocals from background music and sound effects using `Demucs` (`htdemucs`) forced onto CUDA.
- **Speaker Diarization & Voice Profiles:** Identifies speakers with `Deepgram nova-2` and builds peak-energy, non-overlapping reference voice profiles for each speaker.
- **Dual Script Extraction Engine:**
  - **OCR (Subtitles):** Fast sequential burned-in subtitle extraction (`RapidOCR`) with grayscale diff skipping and dark-frame filtering.
  - **Audio (Speech):** Direct speech transcription via `Whisper` (`turbo`) when burned-in subtitles are absent or skipped.
  - **Script Polish & Adaptation:** Batched `Gemini` OCR typo fixing or glossary-consistent rolling-context translation, plus vocal-onset timestamp snapping (`snap_to_vocal_onset`).
- **Zero-Shot Voice Cloning & Emotion Transfer:** Synthesizes English dialogue with `IndexTTS-2.5` (`BigVGAN` CUDA kernel), `-42 dBFS` silence trimming, native `duration_factor` re-pacing, and `ffmpeg atempo` alignment.
- **Non-Verbal Vocal Preservation & Sidechain Ducking:** Preserves laughs, gasps, and breaths outside dubbed dialogue windows (`nonverbal_vocals.wav`) and mixes with smooth FFmpeg sidechain BGM ducking.
- **Studio Web UI:**
  - 6-stage horizontal stepper with per-stage timing telemetry (`Demucs`, `Diarization`, `OCR / Script` or `Speech (Whisper)`, `Polish`, `IndexTTS-2.5`, `Mix & Mux`)
  - Real-time stdout streaming via Server-Sent Events (SSE) + 1.5s polling fallback with a one-click **Copy Logs** debug report button
  - Editable **Script Inspector** tab (`Save Script` / `Save & Synthesize`)
  - Side-by-side & A/B Toggle **Video Monitor** with synced playback controls, HTTP Range scrubbing, and one-click MP4 download

## Performance Benchmark (Tesla T4 GPU — 60s Preview, Audio Mode)

| Stage | Component | Duration |
| :--- | :--- | :--- |
| Stage 1 | Demucs (`htdemucs` on CUDA) | `12.0s` |
| Stage 2 | Diarization (`Deepgram nova-2`) | `2.2s` |
| Stage 3 | Script (`Whisper turbo`) | `19.8s` |
| Stage 4 | Polish (`Gemini`) | `21.9s` |
| Stage 5 | Synthesis (`IndexTTS-2.5`) | `3m 48s` |
| Stage 6 | Mix & Mux (`FFmpeg` sidechain) | `2.6s` |
| **Total** | **End-to-End 60s Preview** | **`4m 46s`** |

## Quick Start (Google Colab T4 GPU)

1. Open `ai_dub_launcher.ipynb` in Google Colab and select a **GPU runtime (T4)**.
2. Add your API keys in **Colab Secrets** (left sidebar key icon):
   - `DEEPGRAM_API_KEY`
   - `GEMINI_API_KEY`
3. Upload source videos to **Google Drive → `MyDrive/AI/`**.
4. Run the launcher cells in order:
   - **Cell 1 — Environment Checklist & Workspace Setup:** Mounts Google Drive (used exclusively for `ai_dub.db`, input videos, and `output/` dubbed MP4s), loads Colab Secrets, clones/updates `/content/ai_dub`, installs `requirements-web.txt`, and prints the 3-item Startup Readiness Checklist.
   - **Cell 2 — Launch Web Studio UI:** Starts `uvicorn web.server:app` on port `8000` and prints your direct Google Colab `proxyPort(8000)` URL.
   - **Cell 3 — Stop / Reset Utility (Optional):** Terminates any running `dub_pipeline.py`, `setup_modules.py`, or `uvicorn` processes.
5. Sign in (or click **Quick Demo Login**) and click **Download Essential Modules** inside the Studio UI to provision all AI models onto Colab's local GPU disk (`/content`).

## Repository Structure

```text
ai_dub/
├── pipeline/
│   ├── __init__.py
│   ├── dub_pipeline.py        # 6-stage dubbing engine (CLI + importable)
│   └── setup_modules.py       # 4-phase local GPU model & environment provisioner
├── web/
│   ├── __init__.py
│   ├── auth.py                # bcrypt + HTTP-only JWT authentication
│   ├── database.py            # SQLAlchemy + SQLite engine (Drive or local)
│   ├── models.py              # ORM models (User, DubbingJob, ScriptEntry, ModelRegistry)
│   ├── server.py              # FastAPI backend (auth, system status, job runner, SSE/polling, Range MP4)
│   └── static/
│       └── index.html         # Landing page + state-driven Studio UI with multi-process terminal
├── screenshots/
│   ├── studio-dashboard.png
│   └── studio-pipeline-logs.png
├── ai_dub_launcher.ipynb      # 3-cell Google Colab launcher (zero outputs)
├── requirements-web.txt       # Web + DB + Auth dependencies
├── README.md
└── .gitignore
```
