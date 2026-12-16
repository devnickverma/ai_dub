"""SQLAlchemy database engine and session management for AI Video Dubbing Studio."""

import os
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

DRIVE_AI_DIR = os.environ.get("AI_DUB_DRIVE_DIR", "/content/drive/MyDrive/AI")


def resolve_db_path() -> Path:
    """Use Drive-persisted SQLite DB when mounted, otherwise fall back to ./ai_dub.db."""
    override = os.environ.get("AI_DUB_DB_PATH")
    if override:
        return Path(override)
    if os.path.isdir(DRIVE_AI_DIR):
        return Path(DRIVE_AI_DIR) / "ai_dub.db"
    return Path(__file__).resolve().parent.parent / "ai_dub.db"


DB_PATH = resolve_db_path()
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all ORM tables if they do not exist."""
    import web.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
