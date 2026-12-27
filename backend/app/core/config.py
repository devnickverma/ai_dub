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
    LOCAL_MODELS_DIR: str = r"D:\ai_dub_models"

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
        return normalize_db_url(self.DATABASE_URL)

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
