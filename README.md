# AI Audio & Video Dubbing Studio

A multi-user, **Bring-Your-Own-Key (BYOK)** AI Audio & Video Dubbing SaaS combining **emotional multi-speaker video dubbing** and a **split-screen PDF narration reader** — running completely in the cloud with zero GPU setup required, plus an optional self-hosted **Google Colab `IndexTTS-2.5` GPU worker** for zero-shot character voice cloning.

> **Architecture Blueprint:** See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system flow diagram, Neon Postgres ER diagram, security model, and planned API contracts.

---

## 1. Product Vision & Core User Tiers

Originally prototyped as a Colab-only dubbing studio, the project is transitioning into a **multi-user BYOK SaaS** with three clear access tiers:

1. **Unauthenticated Visitors:** Product landing page, architecture overview, and sample emotional dubbing & PDF narration previews.
2. **Signed-In Cloud Users (BYOK Gemini + Deepgram):** Unlocks **AI Video Dubbing** (multi-speaker STT, script adaptation, emotional TTS, BGM mixing) and the **Split-Screen PDF Narration Reader** with zero GPU setup.
3. **Advanced GPU Users (Optional Colab `IndexTTS-2.5` Endpoint):** Unlocks zero-shot character voice cloning and emotion transfer by running a standalone 2-cell Colab worker notebook and pasting their live `https://` endpoint URL + bearer token in Settings.

---

## 2. Emotional Speech, Transcription & Narration Engine

| Engine | Role | Capabilities & Pricing Notes |
| :--- | :--- | :--- |
| **`Deepgram nova-3`** | Speech-to-Text + Speaker Diarization | Pre-recorded transcription and speaker labels starting at ~$0.0043/min (batch mono) and ~$0.0052/min (multilingual); streaming/diarization add-ons vary by mode/tier. New Deepgram accounts include **$200 free credit**. |
| **`Gemini` (LLM)** | Script Adaptation & PDF Cleanup | Translates/adapts video dialogue with consistent character glossaries and rewrites raw PDF page text into natural, listenable prose with tone cues and vocal events. |
| **`Gemini 3.8 Flash TTS`** *(Default)* | Primary Emotional TTS (`v1beta`, `gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts`) | **Turn-level acting styles** go in `speech_metadata.style` (e.g., *"whispered urgently"*, *"ecstatic, breathless disbelief"*) with `speech_metadata.speaker` for multi-speaker scenes; **point-in-time non-verbal cues & pauses** sit inline in angle brackets (e.g., `<short pause>`, laughs, sighs, coughs, gasps) inside a verbatim transcript. Supports 30 studio voices, 2,000+ Extended Voice Library voices, Voice Design, and voice replication. Free tier on Google AI Studio (data used to improve products); paid tier is **$0.50 / 1M text tokens** & **$9.00 / 1M audio tokens** through Dec 31, 2026 ($1.00 / $18.00 starting Jan 1, 2027). |
| **`Deepgram Flux TTS`** *(Selectable)* | Fast Conversation-Native TTS | ~80ms time to first audio (**$0.0450 / 1k chars** Pay As You Go). Controlled via per-connection `expressivity` (`-2` calm/flat to `+2` animated, beta) and `speed` (`0.85`–`1.15` in `0.05` steps). Does **not** use SSML or inline laugh/pause tags. |
| **Colab `IndexTTS-2.5`** *(Optional)* | Zero-Shot Character Voice Cloning | Optional self-hosted GPU worker exposed via HTTPS tunnel + bearer token for exact character voice cloning from reference audio clips. |

---

## 3. Proposed SaaS Tech Stack

- **Frontend (`frontend/`):** Next.js (App Router) + Tailwind CSS + `PDF.js` (client-side PDF page rendering to minimize server RAM/storage), deployed on **Vercel**.
- **Backend API (`backend/`):** Python **FastAPI** + **SQLAlchemy 2.0** + **PyMuPDF** (lazy per-page PDF text extraction) + **FFmpeg** (lightweight audio stitching & short-clip muxing). User keys are decrypted in memory only during outbound API calls. *(Long MP4 processing accounts for free-tier PaaS sleep, RAM, and ephemeral disk limits.)*
- **Database & Object Storage (`Neon Serverless Postgres` — `console.neon.tech`):**
  - Free tier specs: **1 GB Postgres storage** per project (up to 20 GB total), **100 CU-hours/project/month** (autoscaling up to 2 CU / 8 GB RAM, scales to zero after 5 min idle), **5 GB Object Storage** per project (for PDFs and cached page/segment audio), and **5 GB egress/project/month**.
- **Optional GPU Worker (`colab-worker/`):** Standalone 2-cell Google Colab notebook launching `IndexTTS-2.5` behind FastAPI + HTTPS tunnel + bearer token with a `/health` endpoint.

---

## 4. Security Architecture (BYOK Keys, Auth & SSRF Guards)

- **Custom Email/Password Authentication (Current Scope):** Signup, Login, and Logout backed by `users` in Neon Postgres using `bcrypt` password hashing and HTTP-only signed JWT session cookies. *(Google Sign-In / OAuth and Google Drive integration are deferred to Future Development.)*
- **API Key Encryption at Rest:** `gemini_key_encrypted`, `deepgram_key_encrypted`, and `indextts_token_encrypted` are encrypted with **AES-256-GCM** or **Fernet** using a server-side `MASTER_ENCRYPTION_KEY` stored exclusively in environment variables (never in Postgres or Git).
- **Write-Only Masked UI:** Settings endpoints return only masked hints (`Configured ••••9a2f`) and live validation status (`Valid` / `Invalid`). Plaintext keys are decrypted strictly in backend memory per request.
- **Per-Feature Access Gating:**
  - Logged out → Landing page & sample previews
  - Logged in, no keys → Onboarding modal linking to Google AI Studio & Deepgram free credits
  - Gemini + Deepgram keys saved → Unlocks Cloud Video Dubbing & PDF Narration Reader
  - Colab `IndexTTS-2.5` endpoint verified → Unlocks Zero-Shot Voice Cloning mode
- **SSRF Protection on Custom Colab Endpoints:** Enforces `https://` only, blocks loopback/private/link-local IP ranges (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`), enforces short timeouts, and attaches the user's bearer token on every worker request.

---

## 5. Relational Database Schema (Neon Postgres — 6 Tables)

```mermaid
erDiagram
    users ||--o| user_integrations : has
    users ||--o{ projects : owns
    users ||--o{ usage_logs : records
    projects ||--o{ script_segments : contains
    projects ||--o{ pdf_pages : contains

    users {
        int id PK
        string username
        string email UK
        string password_hash
        string role
        timestamp created_at
    }
    user_integrations {
        int id PK
        int user_id FK
        text gemini_key_encrypted
        text deepgram_key_encrypted
        text indextts_url
        text indextts_token_encrypted
        string preferred_tts_provider
        timestamp updated_at
    }
    projects {
        int id PK
        int user_id FK
        string type
        string title
        text source_file_url
        string status
        timestamp created_at
    }
    script_segments {
        int id PK
        int project_id FK
        int page_or_chunk
        string speaker_label
        string voice_id
        string emotion_style
        float start_sec
        float end_sec
        text source_text
        text adapted_text
        text audio_url
    }
    pdf_pages {
        int id PK
        int project_id FK
        int page_number
        text raw_text
        text narration_script
        text audio_url
        float duration_sec
        string status
    }
    usage_logs {
        int id PK
        int user_id FK
        string provider
        string operation
        float chars_or_seconds
        string status
        timestamp created_at
    }
```

---

## 6. Split-Screen PDF Narration Reader Workflow

1. **Upload & Lazy Extraction:** User uploads a PDF → stored in Neon Object Storage; `PyMuPDF` extracts raw text lazily per page (avoiding upfront processing of large PDFs).
2. **Left Pane (`PDF.js`):** Crisp client-side PDF page rendering with `Prev / Next / Jump to page` controls.
3. **Right Pane (Narration Console):** Gemini-cleaned natural spoken script (stripping broken line wraps, headers, and page numbers, optionally inserting `<short pause>` and vocal cues), engine picker (`Gemini 3.8 Flash TTS` default or `Deepgram Flux TTS`), `Play / Pause`, speed (`0.8x`–`1.5x`), and `Auto-advance to next page`.
4. **Smart Caching & Prefetch:** Generated audio is cached per page in Object Storage (`pdf_pages`). While Page *N* plays, Page *N+1* pre-generates in the background to minimize wait time and avoid wasting API credits on unread pages.

---

## 7. Target Repository Structure (Planned Transition)

> **Note:** The existing `pipeline/`, `web/`, and `ai_dub_launcher.ipynb` files remain in the root as the active **v2 Colab prototype baseline** during migration.

```text
ai_dub/
├── frontend/                 # Next.js (App Router) + Tailwind CSS + PDF.js (Vercel)
├── backend/                  # FastAPI + SQLAlchemy 2.0 + Neon Postgres + PyMuPDF + FFmpeg
│   └── app/
│       ├── api/              # auth, integrations (BYOK vault), dubbing, pdf, usage
│       ├── core/             # config, security (JWT/bcrypt), crypto (AES-256-GCM/Fernet), ssrf
│       ├── models/           # 6 SQLAlchemy ORM tables
│       └── services/         # deepgram_service, gemini_service, tts_router, pdf_service
├── colab-worker/             # Standalone 2-cell IndexTTS-2.5 worker notebook + FastAPI server
├── docs/
│   └── ARCHITECTURE.md       # ER diagram, BYOK encryption flow, API contracts
├── legacy-v2/                # (Planned archive location for current pipeline/, web/, launcher)
└── README.md                 # Master product vision, stack, schema, roadmap & setup
```

---

## 8. Phased Build Roadmap & Future Development

- **Phase 1 (Current):** Product vision, SaaS architecture blueprint, 6-table Neon ER diagram, and repository documentation (`README.md` + `docs/ARCHITECTURE.md`).
- **Phase 2:** Scaffold `backend/` with Neon Postgres connection, 6-table Alembic/SQLAlchemy migrations, custom email/password auth, and encrypted BYOK key vault APIs.
- **Phase 3:** Build `frontend/` (Next.js App Router + Tailwind CSS) with landing page, auth pages, BYOK onboarding/settings modal, and gated dashboard.
- **Phase 4:** Implement Cloud PDF Narration Reader (`PDF.js` + lazy `PyMuPDF` + Gemini script cleanup + `Gemini 3.8 Flash TTS` / `Deepgram Flux TTS` + next-page prefetch).
- **Phase 5:** Implement Cloud Video Dubbing Studio (`Deepgram nova-3` + Gemini glossary/emotion adaptation + `Gemini 3.8 Flash TTS` / `Deepgram Flux TTS` + audio/video muxing + Script Inspector).
- **Phase 6:** Add standalone `colab-worker/` 2-cell `IndexTTS-2.5` endpoint notebook + SSRF-safe connection test & zero-shot voice cloning toggle.

### Future Development (Out of Scope for v1 SaaS)
- **Google Drive integration** (connecting user's Drive for large video inputs, dubbed outputs, and persistent asset backup)
- **Google Sign-In / OAuth login** (optional convenience layer via Neon Managed Auth or Google OAuth)
- **Multi-speaker overlapping dialogue & custom voice cloning presets**
- **Team workspaces & billing/usage alerts**

---

<details>
<summary>Legacy v2 Colab Prototype Screenshots & Tesla T4 Benchmark</summary>

![Studio Dashboard](screenshots/studio-dashboard.png)

![Live Pipeline Logs & Timings](screenshots/studio-pipeline-logs.png)

| Stage | Component | Duration (60s Preview, T4 GPU) |
| :--- | :--- | :--- |
| Stage 1 | Demucs (`htdemucs` on CUDA) | `12.0s` |
| Stage 2 | Diarization | `2.2s` |
| Stage 3 | Whisper `turbo` | `19.8s` |
| Stage 4 | Polish (`Gemini`) | `21.9s` |
| Stage 5 | Synthesis (`IndexTTS-2.5`) | `3m 48s` |
| Stage 6 | Mix & Mux (`FFmpeg` sidechain) | `2.6s` |
| **Total** | **End-to-End 60s Preview** | **`4m 46s`** |

</details>
