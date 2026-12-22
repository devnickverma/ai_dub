"""FastAPI application entrypoint for AI Audio & Video Dubbing Studio SaaS."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, health, integrations, pdf, projects, usage, video
from app.core.config import settings

app = FastAPI(
    title="AI Audio & Video Dubbing Studio API",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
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
app.include_router(usage.router)
