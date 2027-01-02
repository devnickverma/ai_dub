"""Pydantic schemas for Phase 5 Video Dubbing Studio."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

TargetLanguageOption = Literal["EN", "ZH", "JA", "ES", "AR"]
DubTtsEngineOption = Literal["colab_indextts"]


class VideoProjectSummaryOut(BaseModel):
    id: str
    title: str
    status: str
    description: Optional[str] = None
    file_size_bytes: Optional[int] = None
    target_language: str = "EN"
    tts_engine: str = "colab_indextts"
    duration_sec: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    has_audio: bool = True
    video_ready: bool = False
    segment_count: int = 0
    queue_status: str = "idle"
    queue_position: Optional[int] = None
    progress_pct: int = 0
    stage_label: Optional[str] = None
    eta_seconds: Optional[int] = None
    error: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class RenameVideoProjectRequest(BaseModel):
    model_config = {"str_strip_whitespace": True, "extra": "forbid"}

    title: str = Field(min_length=1, max_length=255)


class VideoProjectRenameOut(BaseModel):
    id: str
    title: str


class SpeakerProfileOut(BaseModel):
    speaker_label: str
    voice_id: str
    median_f0_hz: float
    inferred_gender: Literal["male", "female"]
    age_group: str = "adult"
    archetype: str = "speaker"


class VideoSegmentOut(BaseModel):
    id: str
    index: int
    speaker_label: str
    voice_id: Optional[str] = None
    start_sec: float
    end_sec: float
    source_text: str
    adapted_text: str
    detected_language: Optional[str] = None
    detected_languages: list[str] = []
    orig_rms_db: Optional[float] = None
    dub_rms_db_after: Optional[float] = None
    gain_db: Optional[float] = None
    distance_eq: bool = False
    atempo: Optional[float] = None
    has_audio: bool = False


class GenerateDubRequest(BaseModel):
    target_language: TargetLanguageOption = "EN"
    tts_engine: DubTtsEngineOption = "colab_indextts"
    bg_volume: float = Field(default=0.12, ge=0.0, le=0.25)
    tone_brief: Optional[str] = Field(default=None, max_length=400)
    include_subtitles: bool = True
    clip_start_sec: Optional[float] = Field(default=None, ge=0.0)
    clip_end_sec: Optional[float] = Field(default=None, gt=0.0)
    fast_separation: Optional[bool] = None
    force_regenerate: bool = False


class RegenerateSegmentRequest(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=600)
    voice_id: Optional[str] = None
    tts_engine: Optional[DubTtsEngineOption] = None


class VideoJobStatusOut(BaseModel):
    project_id: str
    state: Literal["idle", "running", "completed", "failed", "cancelled"] = "idle"
    queue_status: str = "idle"
    queue_position: Optional[int] = None
    stage: str = "idle"
    percent: int = 0
    eta_seconds: Optional[int] = None
    current_step: int = 0
    total_steps: int = 0
    target_language: str = "EN"
    tts_engine: str = "cloud_deepgram"
    bg_volume: float = 0.12
    video_ready: bool = False
    video_stale: bool = False
    video_duration_sec: Optional[float] = None
    speaker_map: dict[str, str] = {}
    speaker_profiles: dict[str, SpeakerProfileOut] = {}
    warning: Optional[str] = None
    error: Optional[str] = None
    segments: list[VideoSegmentOut] = []
