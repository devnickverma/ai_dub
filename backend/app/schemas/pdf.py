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
    fallback_text_models: list[str] = []
    gemini_voices: list[VoiceOptionOut]
    deepgram_voices: list[VoiceOptionOut]


class PdfProjectSummaryOut(BaseModel):
    id: str
    title: str
    status: str
    description: Optional[str] = None
    file_size_bytes: Optional[int] = None
    page_count: int
    generated_pages_count: int
    scripts_done: int = 0
    audio_done: int = 0
    clips_done: int = 0
    total_pages: int = 0
    queue_status: str = "idle"
    queue_position: Optional[int] = None
    progress_pct: int = 0
    stage_label: Optional[str] = None
    eta_seconds: Optional[int] = None
    error: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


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
    scripts_done: int = 0
    audio_done: int = 0
    clips_done: int = 0
    total_pages: int = 0
    created_at: datetime
    pages: list[PdfPageSummaryOut]


class PdfPageOut(BaseModel):
    project_id: str
    page_number: int
    page_count: int
    raw_text: str
    has_text: bool = True
    is_image_based: bool = False
    narration_script: Optional[str] = None
    emotion_style: Optional[str] = None
    voice_id: Optional[str] = None
    audio_url: Optional[str] = None
    duration_sec: Optional[float] = None
    status: str
    cached: bool = False
    model_used: Optional[str] = None
    fallback_attempts: list[dict[str, str]] = []


class RenamePdfProjectRequest(BaseModel):
    model_config = {"str_strip_whitespace": True, "extra": "forbid"}

    title: str = Field(min_length=1, max_length=255)


class PdfProjectRenameOut(BaseModel):
    id: str
    title: str


class PrepareScriptRequest(BaseModel):
    mode: Literal["auto", "exact", "clean", "manga"] = "auto"
    emotional_cues: bool = True
    tone_hint: Optional[str] = Field(default=None, max_length=255)
    preferred_text_model: str = "auto"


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


DocTypeOption = Literal[
    "auto",
    "manga_comic",
    "fiction_storybook",
    "educational_textbook",
    "notes_study",
    "research_report",
    "business_slides",
    "qa_worksheet",
    "exact_verbatim",
    "other_custom",
]


DetailLevelOption = Literal["concise", "moderate", "descriptive"]
VideoQualityOption = Literal["draft", "balanced", "crisp", "master"]
FramingModeOption = Literal["auto", "fit_page", "16:9"]


class DocProfileSummaryOut(BaseModel):
    doc_type: str
    tone: str
    reading_order: str = "ltr"
    suggested_expressivity: int = 0
    language_hint: str = "en"
    source: str = "auto_ai"
    language_note: Optional[str] = None


TtsEngineOption = Literal["cloud_deepgram", "colab_indextts"]


class GenerateVideoRequest(BaseModel):
    start_page: Optional[int] = Field(default=None, ge=1)
    end_page: Optional[int] = Field(default=None, ge=1)
    voice_id: str = "aura-2-thalia-en"
    tts_engine: TtsEngineOption = "cloud_deepgram"
    expressivity: Optional[int] = Field(default=0, ge=-2, le=2)
    speed: float = Field(default=1.0, ge=0.5, le=1.5)
    mode: Literal["auto", "exact", "clean", "manga"] = "auto"
    doc_type: DocTypeOption = "auto"
    detail_level: DetailLevelOption = "moderate"
    quality: VideoQualityOption = "crisp"
    framing: FramingModeOption = "auto"
    skip_pages: Optional[str] = Field(default=None, max_length=255)
    auto_skip_boilerplate: bool = False
    include_subtitles: bool = True
    custom_brief: Optional[str] = Field(default=None, max_length=500)
    force_regenerate: bool = False
    retry_failed_only: bool = False


class RegeneratePageRequest(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=1000)
    voice_id: Optional[str] = None
    tts_engine: Optional[TtsEngineOption] = None
    expressivity: Optional[int] = Field(default=None, ge=-2, le=2)
    speed: Optional[float] = Field(default=None, ge=0.5, le=1.5)
    detail_level: Optional[DetailLevelOption] = None


class ToggleSkipPageRequest(BaseModel):
    skipped: bool
    skip_reason: Optional[str] = Field(default=None, max_length=255)


class PdfPageStatusOut(BaseModel):
    page_number: int
    status: str
    duration_sec: Optional[float] = None
    prev_duration_sec: Optional[float] = None
    has_audio: bool = False
    skipped: bool = False
    skip_reason: Optional[str] = None
    last_prompt: Optional[str] = None
    voice_id: Optional[str] = None
    expressivity: int = 0
    speed: float = 1.0
    model_used: Optional[str] = None
    dg_breaks_applied: Optional[int] = None
    script_chars: Optional[int] = None
    updated_at: Optional[datetime] = None
    message: Optional[str] = None


class PdfJobStatusOut(BaseModel):
    project_id: str
    state: Literal["idle", "running", "completed", "failed", "cancelled"] = "idle"
    queue_status: str = "idle"
    queue_position: Optional[int] = None
    stage: str = "idle"
    eta_seconds: Optional[int] = None
    current_page: int = 0
    total_pages: int = 0
    scripts_done: int = 0
    audio_done: int = 0
    clips_done: int = 0
    start_page: int = 1
    end_page: int = 1
    percent: int = 0
    model_used: Optional[str] = None
    video_ready: bool = False
    video_stale: bool = False
    video_duration_sec: Optional[float] = None
    video_updated_at: Optional[datetime] = None
    error: Optional[str] = None
    failed_pages: list[int] = []
    doc_profile: Optional[DocProfileSummaryOut] = None
    pages: list[PdfPageStatusOut] = []
