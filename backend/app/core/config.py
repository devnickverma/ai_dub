"""Application settings loaded from environment / backend/.env."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


def normalize_db_url(url: str) -> str:
    """Normalize postgresql:// or postgres:// URLs to postgresql+psycopg://."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = "sqlite:///./backend_dev.db"
    JWT_SECRET_KEY: str = "dev-insecure-jwt-secret-change-in-production"
    JWT_SECRET: str = ""
    MASTER_ENCRYPTION_KEY: str = ""
    CORS_ORIGINS: str = "http://localhost:3000"
    CORS_ORIGIN_REGEX: str = r"^https://[a-z0-9-]+(?:-[a-z0-9-]+)*\.vercel\.app$"
    COOKIE_SECURE: bool = False
    STORAGE_DIR: str = "storage"
    MAX_PDF_UPLOAD_MB: int = 50
    DEEPGRAM_TTS_CONCURRENCY: int = 8
    DEEPGRAM_REGION: str = "global"
    DEMO_LOCAL_MODE: bool = False
    USE_LOCAL_SQLITE: bool = False
    LOCAL_DEMO_QUALITY: bool = False
    LOCAL_DB_FALLBACK: bool = False
    LOCAL_SQLITE_PATH: str = "ai_dub.db"
    LOCAL_FFMPEG_WORKERS: int = 2
    LOCAL_MODELS_DIR: str = r"D:\ai_dub_models"
    SPEAKER_EMBEDDING_ONNX_PATH: str = ""
    USE_VOICE_REGISTRY: bool = True
    USE_DEEPGRAM_SEED_AUDIO: bool = False

    # Optional R2 / S3-compatible object storage (for persistent cloud media)
    OBJECT_STORAGE_ENDPOINT: str = ""
    OBJECT_STORAGE_BUCKET: str = ""
    OBJECT_STORAGE_ACCESS_KEY: str = ""
    OBJECT_STORAGE_SECRET_KEY: str = ""

    @property
    def effective_models_dir(self) -> Path:
        cand = Path(self.LOCAL_MODELS_DIR)
        if cand.drive and Path(cand.drive + "\\").exists():
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        fallback = BACKEND_ROOT / self.STORAGE_DIR / "models_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    @property
    def effective_database_url(self) -> str:
        if self.DEMO_LOCAL_MODE or self.USE_LOCAL_SQLITE:
            sqlite_cfg = Path(self.LOCAL_SQLITE_PATH or "ai_dub.db")
            sqlite_path = sqlite_cfg if sqlite_cfg.is_absolute() else (BACKEND_ROOT / sqlite_cfg)
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{sqlite_path.as_posix()}"
        return normalize_db_url(self.DATABASE_URL)

    @property
    def is_local_demo_mode(self) -> bool:
        return bool(self.DEMO_LOCAL_MODE or self.LOCAL_DEMO_QUALITY)

    @property
    def effective_ffmpeg_workers(self) -> int:
        if self.is_local_demo_mode:
            return max(1, min(4, int(self.LOCAL_FFMPEG_WORKERS or 2)))
        return 1

    @property
    def effective_deepgram_tts_concurrency(self) -> int:
        cap = 15 if (self.is_local_demo_mode or (self.DEEPGRAM_REGION or "global").strip().lower() == "global") else 4
        return max(1, min(cap, int(self.DEEPGRAM_TTS_CONCURRENCY or 8)))

    @property
    def effective_jwt_secret(self) -> str:
        return self.JWT_SECRET.strip() or self.JWT_SECRET_KEY

    @property
    def cors_origins_list(self) -> list[str]:
        raw = (self.CORS_ORIGINS or "").strip()
        if raw.startswith("[") and raw.endswith("]"):
            raw = raw[1:-1]
        origins: list[str] = []
        for part in raw.split(","):
            cleaned = part.strip().strip("\"'").strip().rstrip("/")
            if cleaned:
                origins.append(cleaned)
        return origins


settings = Settings()
