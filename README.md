# AI Audio & Video Dubbing Studio

A multi-user, **Bring-Your-Own-Key (BYOK)** AI Audio SaaS combining **Cloud AI Video Dubbing** and a **Split-Screen PDF Narration Reader** — running in the cloud with zero GPU setup required, plus an optional self-hosted **Google Colab `IndexTTS-2.5` GPU worker** for zero-shot character voice cloning.

### Current Status
- [x] **Phase 1:** SaaS architecture blueprint, 6-table Neon Postgres ER diagram & documentation
- [x] **Phase 2:** FastAPI backend, Alembic migrations, email/password JWT auth, AES-256-GCM BYOK vault & SSRF guard
- [x] **Phase 3:** Next.js 16 (App Router) + Tailwind CSS v4 frontend, auth flow, gating & BYOK Vault UI
- [ ] **Phase 4:** Cloud PDF Narration Reader (`PDF.js` + lazy `PyMuPDF` + Gemini cleanup + next-page prefetch)
- [ ] **Phase 5:** Cloud Video Dubbing Studio (`Deepgram nova-3` + Gemini adaptation + emotional TTS + FFmpeg mux)
- [ ] **Phase 6:** Standalone 2-cell Colab `IndexTTS-2.5` GPU worker (`colab-worker/`)

---

## Repository Structure

```text
ai_dub/
├── backend/         # FastAPI API, SQLAlchemy 2.0 ORM, Alembic migrations, AES-256-GCM BYOK vault & tests
├── frontend/        # Next.js 16 (App Router, TypeScript) + Tailwind CSS v4 SaaS UI & /api proxy
├── colab-worker/    # Placeholder for standalone 2-cell Colab IndexTTS-2.5 GPU worker (Phase 6)
├── docs/            # Architecture blueprint, Mermaid ER diagram, BYOK flow & API contracts
├── legacy-v2/       # Archived v2 Colab-only prototype (pipeline/, web/, launcher, screenshots)
└── README.md        # Project overview, stack, security model & local quick start
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Next.js 16 (App Router, TypeScript), Tailwind CSS v4, `PDF.js` *(Phase 4)* |
| **Backend** | FastAPI (Python 3.10+), SQLAlchemy 2.0, Alembic, `PyMuPDF` + `FFmpeg` *(Phase 4/5)* |
| **Database** | Neon Serverless Postgres (single direct `DATABASE_URL`) & Neon Object Storage |
| **Primary TTS (Default)** | `Gemini 3.8 Flash TTS` (`speech_metadata.style` + inline `<short pause>` / vocal cues) |
| **STT & Expressive TTS** | `Deepgram nova-3` (STT/diarization) & `Deepgram Flux TTS` (`expressivity` dial `-2` to `+2`) |
| **Optional GPU Worker** | Self-hosted Google Colab `IndexTTS-2.5` endpoint (HTTPS + bearer token) |

---

## Security & Authentication Summary

- **Custom Email/Password Auth:** Signup, login, and logout backed by Neon Postgres (`bcrypt` password hashing + HTTP-only `SameSite=lax` JWT cookies). *No Google Sign-In or Google Drive integration in v1.*
- **AES-256-GCM Key Vault:** User `gemini_api_key`, `deepgram_api_key`, and `indextts_token` values are encrypted at rest using a server-side `MASTER_ENCRYPTION_KEY` and decrypted strictly in memory per request.
- **Write-Only Masked UI:** Endpoints return only masked hints (e.g. `••••9a2f`); plaintext keys are never stored in `localStorage` or `sessionStorage`.
- **SSRF Guard:** Custom Colab worker URLs require `https://` and block loopback, private, and link-local IP ranges.

---

## Quick Start (Local Development)

### 1. Backend (`backend/`)
Copy `backend/.env.example` to `backend/.env` and fill in your Neon direct `DATABASE_URL`, `JWT_SECRET`, and `MASTER_ENCRYPTION_KEY`, then run:

```bash
cd backend
python -m pip install -r requirements.txt
python -m alembic upgrade head
python -m uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (`frontend/`)
Copy `frontend/.env.example` to `frontend/.env.local` (defaults to `http://127.0.0.1:8000`), then run:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

---

## Architecture & Database

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full BYOK request flow diagram, 6-table Neon Postgres Mermaid ER diagram (`users`, `user_integrations`, `projects`, `script_segments`, `pdf_pages`, `usage_logs`), and API contract table.

---

<details>
<summary>Legacy v2 Colab Prototype Archive (legacy-v2/)</summary>

The original Colab-only v2 prototype is archived in [`legacy-v2/`](legacy-v2/README.md).

![Studio Dashboard](legacy-v2/screenshots/studio-dashboard.png)

![Live Pipeline Logs & Timings](legacy-v2/screenshots/studio-pipeline-logs.png)

</details>
