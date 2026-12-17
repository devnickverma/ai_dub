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
    DIRECT_DATABASE_URL: str = ""
    JWT_SECRET: str = "dev-insecure-jwt-secret-change-in-production"
    MASTER_ENCRYPTION_KEY: str = ""
    CORS_ORIGINS: str = "http://localhost:3000"
    COOKIE_SECURE: bool = False

    @property
    def effective_database_url(self) -> str:
        return normalize_db_url(self.DATABASE_URL)

    @property
    def effective_direct_url(self) -> str:
        raw = self.DIRECT_DATABASE_URL.strip() or self.DATABASE_URL
        return normalize_db_url(raw)

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


settings = Settings()
