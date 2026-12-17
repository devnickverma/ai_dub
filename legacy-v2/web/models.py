"""Normalized SQLAlchemy ORM models for AI Video Dubbing Studio."""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from web.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(128), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="member")  # owner | member
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    jobs = relationship("DubbingJob", back_populates="user", cascade="all, delete-orphan")


class DubbingJob(Base):
    __tablename__ = "dubbing_jobs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    video_name = Column(String(255), nullable=False)
    video_path = Column(Text, nullable=False)
    mode = Column(String(32), nullable=False, default="preview_60s")
    script_source = Column(String(32), nullable=False, default="auto")
    status = Column(String(32), nullable=False, default="running")
    stage_timings_json = Column(Text, nullable=False, default="{}")
    output_path = Column(Text, nullable=False, default="")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    user = relationship("User", back_populates="jobs")
    script_entries = relationship("ScriptEntry", back_populates="job", cascade="all, delete-orphan")
    chunks = relationship("DubbingChunk", back_populates="job", cascade="all, delete-orphan")


class ScriptEntry(Base):
    __tablename__ = "script_entries"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(Integer, ForeignKey("dubbing_jobs.id"), nullable=False, index=True)
    line_index = Column(Integer, nullable=False)
    speaker_id = Column(Integer, nullable=False, default=0)
    character_name = Column(String(64), nullable=False, default="")
    start_sec = Column(Float, nullable=False, default=0.0)
    end_sec = Column(Float, nullable=False, default=0.0)
    english_text = Column(Text, nullable=False, default="")

    job = relationship("DubbingJob", back_populates="script_entries")


class DubbingChunk(Base):
    __tablename__ = "dubbing_chunks"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(Integer, ForeignKey("dubbing_jobs.id"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    start_sec = Column(Float, nullable=False, default=0.0)
    end_sec = Column(Float, nullable=False, default=0.0)
    status = Column(String(32), nullable=False, default="pending")  # pending | completed
    utterances_json = Column(Text, nullable=False, default="[]")
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    job = relationship("DubbingJob", back_populates="chunks")


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, index=True)
    model_key = Column(String(64), unique=True, nullable=False, index=True)
    display_name = Column(String(128), nullable=False)
    storage_location = Column(String(20), nullable=False, default="missing")  # local | drive | missing
    local_path = Column(Text, nullable=False, default="")
    drive_path = Column(Text, nullable=False, default="")
    size_mb = Column(Float, nullable=False, default=0.0)
    verified_at = Column(DateTime(timezone=True), nullable=True)
