# AI Audio & Video Dubbing Studio — SaaS Architecture Blueprint

This document defines the target architecture, security model, relational database schema, and API contracts for the **Multi-User Bring-Your-Own-Key (BYOK) AI Audio SaaS** pivot.

> **Legacy Archive:** The original v2 Colab-only prototype (`pipeline/`, `web/`, `ai_dub_launcher.ipynb`) is archived in `legacy-v2/`, while active SaaS development lives in `backend/` and `frontend/`.

---

## 1. System Topology & 3-Tier Access Model

| Tier | Authentication & Keys | Unlocked Capabilities |
| :--- | :--- | :--- |
| **1. Unauthenticated Visitor** | Logged out | Product landing page, architecture overview, and sample emotional dubbing / PDF narration previews. |
| **2. Signed-In Cloud User** | Email/Password + `GEMINI_API_KEY` + `DEEPGRAM_API_KEY` | **AI Video Dubbing** (`Deepgram nova-3` STT/diarization, `Gemini` adaptation, `Gemini 3.8 Flash TTS` / `Deepgram Flux TTS`, BGM mix) & **Split-Screen PDF Narration Reader** with zero GPU setup. |
| **3. Advanced GPU User** | Cloud User + verified Colab `IndexTTS-2.5` HTTPS endpoint + bearer token | **Zero-Shot Character Voice Cloning & Emotion Transfer** routed to the user's standalone 2-cell Colab GPU worker. |

---

## 2. BYOK Security, Encryption & Request Flow

- **Custom Authentication (Current Release):** Email/password signup and login backed by `users` in Neon Postgres (`bcrypt` password hashing + HTTP-only signed JWT session cookies). *Google Sign-In / OAuth and Google Drive integration are deferred to Future Development.*
- **Key Encryption at Rest:** `gemini_key_encrypted`, `deepgram_key_encrypted`, and `indextts_token_encrypted` are encrypted using **AES-256-GCM** (or **Fernet**) with a server-side `MASTER_ENCRYPTION_KEY` stored exclusively in environment variables (never in Postgres or Git).
- **Write-Only Masked UI:** Settings endpoints return only masked hints (e.g., `Configured ••••9a2f`) and validation status (`Valid` / `Invalid`). Plaintext keys are decrypted strictly in backend memory for the duration of an outbound API call.
- **SSRF Guard on Custom Colab Endpoints:**
  - Enforces `https://` scheme only.
  - Resolves DNS and blocks loopback, private, and link-local CIDR ranges (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`).
  - Enforces short request timeouts and attaches `Authorization: Bearer <decrypted_token>` on every worker request.

```mermaid
flowchart LR
    U["Browser (Next.js + Tailwind + PDF.js)"] -->|"HTTPS + HTTP-only JWT Cookie"| API["FastAPI Backend (PaaS)"]
    API -->|"bcrypt / JWT & Encrypted Keys"| DB["Neon Serverless Postgres + Object Storage"]
    ENV["MASTER_ENCRYPTION_KEY (Env Var)"] -.->|"Decrypts in Memory Only"| API
    API -->|"User Deepgram Key"| DG["Deepgram nova-3 STT & Flux TTS"]
    API -->|"User Gemini Key"| GM["Gemini Script Adapter & 3.8 Flash TTS"]
    API -->|"SSRF Guard + HTTPS + Bearer Token"| CW["User Colab IndexTTS-2.5 Worker (Optional GPU)"]
```

---

## 3. Relational Database Schema (Neon Serverless Postgres)

Hosted on **Neon Serverless Postgres** (`console.neon.tech`) using a single direct `DATABASE_URL` (free tier: 1 GB Postgres storage/project, 100 CU-hours/month autoscaling up to 2 CU / 8 GB RAM with scale-to-zero after 5 min idle, 5 GB Object Storage/project, 5 GB egress/month).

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

### Table Breakdown

1. **`users`**: `id`, `username`, `email` (unique), `password_hash`, `role` (`owner` | `member`), `created_at`.
2. **`user_integrations`**: `id`, `user_id` (FK → `users.id`), `gemini_key_encrypted`, `deepgram_key_encrypted`, `indextts_url`, `indextts_token_encrypted`, `preferred_tts_provider` (`gemini_tts` | `deepgram_flux` | `indextts`), `updated_at`.
3. **`projects`**: `id`, `user_id` (FK → `users.id`), `type` (`video_dub` | `pdf_narration`), `title`, `source_file_url`, `status`, `created_at`.
4. **`script_segments`**: `id`, `project_id` (FK → `projects.id`), `page_or_chunk`, `speaker_label`, `voice_id`, `emotion_style`, `start_sec`, `end_sec`, `source_text`, `adapted_text`, `audio_url`.
5. **`pdf_pages`**: `id`, `project_id` (FK → `projects.id`), `page_number`, `raw_text`, `narration_script`, `audio_url`, `duration_sec`, `status`.
6. **`usage_logs`**: `id`, `user_id` (FK → `users.id`), `provider` (`deepgram` | `gemini` | `indextts`), `operation`, `chars_or_seconds`, `status`, `created_at`.

---

## 4. Planned Backend API Contracts

| Group | Method & Path | Purpose |
| :--- | :--- | :--- |
| **Auth** | `POST /api/auth/register` | Validate username/email/password, hash with `bcrypt`, create `users` row, set HTTP-only JWT cookie. |
| **Auth** | `POST /api/auth/login` | Verify email/password against Neon Postgres and set HTTP-only JWT cookie. |
| **Auth** | `POST /api/auth/logout` | Clear session cookie. |
| **Auth** | `GET /api/auth/me` | Return authenticated user profile and feature-gating status (`has_gemini`, `has_deepgram`, `has_indextts`). |
| **Integrations** | `GET /api/integrations` | Return masked key hints (`Configured ••••9a2f`), `preferred_tts_provider`, and validation status. |
| **Integrations** | `PUT /api/integrations/keys` | Encrypt & store `gemini_api_key` and/or `deepgram_api_key` via `MASTER_ENCRYPTION_KEY`; validate keys live. |
| **Integrations** | `PUT /api/integrations/indextts` | Validate `https://` + SSRF-safe Colab URL, test `/health` with bearer token, and save encrypted token. |
| **PDF Reader** | `POST /api/pdf/projects` | Upload PDF to Neon Object Storage and create `projects` (`type="pdf_narration"`) record. |
| **PDF Reader** | `GET /api/pdf/projects/{id}/pages/{n}` | Lazy `PyMuPDF` extraction + Gemini script cleanup (`<short pause>`, vocal cues) + cached audio URL if ready. |
| **PDF Reader** | `POST /api/pdf/projects/{id}/pages/{n}/synthesize` | Generate page audio via `Gemini 3.8 Flash TTS` or `Deepgram Flux TTS`, store in Object Storage, and trigger Page `n+1` prefetch. |
| **Video Dub** | `POST /api/dub/projects` | Upload source video/audio clip and create `projects` (`type="video_dub"`) record. |
| **Video Dub** | `POST /api/dub/projects/{id}/run` | Run `Deepgram nova-3` diarization → `Gemini` adaptation → selected TTS (`gemini_tts`, `deepgram_flux`, or `indextts`) → FFmpeg mix/mux. |
| **Video Dub** | `GET/PUT /api/dub/projects/{id}/segments` | Inspect and edit `script_segments` (speaker, voice, emotion style, adapted text) and re-synthesize. |
| **Usage** | `GET /api/usage` | Return per-provider `usage_logs` summaries for the signed-in user. |
| **Colab Worker** | `GET /health` & `POST /synthesize` | Standalone endpoints on user's Colab `IndexTTS-2.5` worker protected by bearer token. |

---

## 5. Emotional Speech Routing & Constraints

| Engine | Role | Controls & Constraints |
| :--- | :--- | :--- |
| **`Deepgram nova-3`** | Primary STT + Speaker Diarization | Batch mono from ~$0.0043/min (~$0.0052/min multilingual; streaming/diarization add-ons vary by tier; $200 free credit for new accounts). |
| **`Gemini` (LLM)** | Script Adapter & PDF Cleaner | Builds consistent character glossaries for video dubbing and rewrites raw PDF text into natural spoken prose. |
| **`Gemini 3.8 Flash TTS`** *(Default)* | Primary Emotional TTS (`v1beta`) | Turn-level acting styles in `speech_metadata.style` + `speech_metadata.speaker`; inline angle-bracket cues (`<short pause>`, laughs, sighs, gasps) in verbatim transcript. 30 studio voices + 2,000+ Extended Voice Library + Voice Design. Free tier on AI Studio; paid $0.50/1M text & $9.00/1M audio tokens through Dec 31, 2026 ($1.00 / $18.00 starting Jan 1, 2027). |
| **`Deepgram Flux TTS`** *(Selectable)* | Fast Conversation-Native TTS | ~80ms TTFA, $0.0450/1k chars PAYG. Controlled via per-connection `expressivity` (`-2` to `+2`, beta) and `speed` (`0.85`–`1.15` in `0.05` steps). **No** SSML or inline laugh/pause tags. |
| **Colab `IndexTTS-2.5`** *(Optional)* | Zero-Shot Character Voice Cloning | Self-hosted GPU worker over HTTPS + bearer token; clones exact character timbre and emotion from reference clips. |
