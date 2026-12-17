"""Pydantic schemas for Split-Screen PDF Narration Reader endpoints."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class VoiceOptionOut(BaseModel):
    id: str
    name: str
    trait: str


class PdfVoicesOut(BaseModel):
    preferred_tts_provider: str
    gemini_models: list[str]
    gemini_voices: list[VoiceOptionOut]
    deepgram_voices: list[VoiceOptionOut]


class PdfProjectSummaryOut(BaseModel):
    id: str
    title: str
    status: str
    page_count: int
    generated_pages_count: int
    created_at: datetime


class PdfPageSummaryOut(BaseModel):
    page_number: int
    status: str
    duration_sec: Optional[float] = None
    has_audio: bool
    has_script: bool


class PdfProjectDetailOut(BaseModel):
    id: str
    title: str
    status: str
    page_count: int
    generated_pages_count: int
    created_at: datetime
    pages: list[PdfPageSummaryOut]


class PdfPageOut(BaseModel):
    project_id: str
    page_number: int
    page_count: int
    raw_text: str
    narration_script: Optional[str] = None
    emotion_style: Optional[str] = None
    voice_id: Optional[str] = None
    audio_url: Optional[str] = None
    duration_sec: Optional[float] = None
    status: str
    cached: bool = False


class PrepareScriptRequest(BaseModel):
    emotional_cues: bool = True
    tone_hint: Optional[str] = Field(default=None, max_length=255)


class UpdateScriptRequest(BaseModel):
    narration_script: str = Field(..., min_length=1)
    emotion_style: Optional[str] = Field(default=None, max_length=255)
    voice_id: Optional[str] = Field(default=None, max_length=128)
    invalidate_audio: bool = False


class NarratePageRequest(BaseModel):
    provider: Optional[Literal["gemini_tts", "deepgram_flux"]] = None
    model: Optional[str] = None
    voice_id: Optional[str] = None
    emotion_style: Optional[str] = Field(default=None, max_length=255)
    speed: float = Field(default=1.0, ge=0.5, le=1.5)
    expressivity: Optional[int] = Field(default=None, ge=-2, le=2)
    emotional_cues: bool = True
    force_regenerate: bool = False
