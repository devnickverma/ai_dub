# Deploying AI Audio & Video Dubbing Studio (Neon + Render + Vercel)

## 1. Neon Postgres
1. Create a Neon project and database (`neondb`).
2. Copy the **direct** connection string (must include `?sslmode=require` and **not** `-pooler`).

---

## 2. Backend on Render (Docker + FFmpeg)
1. Create a new **Web Service** on Render connected to this GitHub repository (or import `render.yaml`).
2. **Runtime:** `Docker` | **Root Directory:** `backend` | **Dockerfile Path:** `Dockerfile`.
3. **Health Check Path:** `/api/health`.
4. **Instances:** Keep `--workers 1` (already configured in `backend/Dockerfile`) so the in-memory FIFO job queue stays consistent.
5. **Environment Variables:**
   - `DATABASE_URL`: Neon direct Postgres URL (`postgresql://...?sslmode=require`)
   - `JWT_SECRET`: Random 48+ byte URL-safe secret
   - `MASTER_ENCRYPTION_KEY`: Base64-encoded 32-byte AES-256-GCM key (`python -c "import base64, os; print(base64.b64encode(os.urandom(32)).decode())"`)
   - `COOKIE_SECURE`: `true`
   - `CORS_ORIGINS`: `https://<your-vercel-domain>.vercel.app`
   - `STORAGE_DIR`: `/tmp/ai_dub_storage` (or a Render Persistent Disk mount path if keeping outputs across deploys)
   - `MAX_PDF_UPLOAD_MB`: `50`
   - Optional R2/S3 vars: `OBJECT_STORAGE_ENDPOINT`, `OBJECT_STORAGE_BUCKET`, `OBJECT_STORAGE_ACCESS_KEY`, `OBJECT_STORAGE_SECRET_KEY`

---

## 3. Frontend on Vercel (Next.js)
1. Import this repository in Vercel and set **Root Directory** to `frontend`.
2. **Environment Variables:**
   - `BACKEND_INTERNAL_URL`: `https://<your-render-service>.onrender.com`
   - `NEXT_PUBLIC_DIRECT_BACKEND_URL`: `https://<your-render-service>.onrender.com` (routes PDF/MP4 uploads directly to Render, bypassing Vercel's ~4.5 MB serverless body limit)
3. Deploy and verify:
   - `GET https://<your-vercel-domain>.vercel.app/api/health` returns `{"status":"ok","database":"connected"}`
   - Register, sign in, and confirm `saas_session` cookie works on both `/api/*` rewrites and direct uploads (`SameSite=None` + `Secure` enabled automatically when `COOKIE_SECURE=true`).
