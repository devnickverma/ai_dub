"""Pydantic schemas for Phase 5 Video Dubbing Studio."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

TargetLanguageOption = Literal["EN", "ZH", "JA", "ES", "AR"]
DubTtsEngineOption = Literal["cloud_deepgram", "local_pocket_tts", "colab_indextts"]


class VideoProjectSummaryOut(BaseModel):
    id: str
    title: str
    status: str
    duration_sec: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    has_audio: bool = True
    video_ready: bool = False
    segment_count: int = 0
    created_at: datetime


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
    tts_engine: DubTtsEngineOption = "cloud_deepgram"
    bg_volume: float = Field(default=0.12, ge=0.0, le=0.25)
    tone_brief: Optional[str] = Field(default=None, max_length=400)
    force_regenerate: bool = False


class RegenerateSegmentRequest(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=600)
    voice_id: Optional[str] = None
    tts_engine: Optional[DubTtsEngineOption] = None


class VideoJobStatusOut(BaseModel):
    project_id: str
    state: Literal["idle", "running", "completed", "failed"] = "idle"
    stage: str = "idle"
    percent: int = 0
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
