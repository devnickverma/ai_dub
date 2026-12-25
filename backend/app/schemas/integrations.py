"""BYOK integrations & Colab worker schemas."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel


class IntegrationUpdateRequest(BaseModel):
    gemini_api_key: Optional[str] = None
    deepgram_api_key: Optional[str] = None
    indextts_url: Optional[str] = None
    indextts_token: Optional[str] = None
    preferred_tts_provider: Optional[Literal["gemini_tts", "deepgram_flux", "indextts"]] = None


class IntegrationStatusOut(BaseModel):
    gemini_configured: bool
    gemini_hint: Optional[str] = None
    deepgram_configured: bool
    deepgram_hint: Optional[str] = None
    indextts_configured: bool
    indextts_url: Optional[str] = None
    indextts_token_hint: Optional[str] = None
    preferred_tts_provider: str
    cloud_ai_ready: bool
    voice_cloning_ready: bool
    updated_at: Optional[datetime] = None


class WorkerConfigRequest(BaseModel):
    worker_url: Optional[str] = None
    worker_token: Optional[str] = None


class WorkerTestRequest(BaseModel):
    indextts_url: Optional[str] = None
    indextts_token: Optional[str] = None
    worker_url: Optional[str] = None
    worker_token: Optional[str] = None


class WorkerHealthOut(BaseModel):
    reachable: bool
    status_code: Optional[int] = None
    url: str
    detail: str
    engine: Optional[str] = None
    gpu: Optional[str] = None
    vram_gb: Optional[float] = None
