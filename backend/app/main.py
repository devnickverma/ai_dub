"""FastAPI application entrypoint for AI Audio & Video Dubbing Studio SaaS."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, health, integrations, pdf, projects, usage, video, voices
from app.core.config import settings
from app.core.database import engine, ensure_schema_columns


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.environ.get("SKIP_STARTUP_SCHEMA_SYNC") != "1":
        ensure_schema_columns(engine)
    yield


app = FastAPI(
    title="AI Audio & Video Dubbing Studio API",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_origin_regex=settings.CORS_ORIGIN_REGEX.strip() or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(integrations.router)
app.include_router(integrations.worker_router)
app.include_router(pdf.router)
app.include_router(projects.router)
app.include_router(video.router)
app.include_router(voices.router)
app.include_router(usage.router)
