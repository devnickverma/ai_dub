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
    COOKIE_SECURE: bool = False
    STORAGE_DIR: str = "storage"
    MAX_PDF_UPLOAD_MB: int = 25

    @property
    def effective_database_url(self) -> str:
        return normalize_db_url(self.DATABASE_URL)

    @property
    def effective_jwt_secret(self) -> str:
        return self.JWT_SECRET.strip() or self.JWT_SECRET_KEY

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


settings = Settings()
