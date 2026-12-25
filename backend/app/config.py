from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: str = "development"
    SCHEMA_VERSION: str = "1.0"
    GUIDANCE_CATALOG_VERSION: str = "1.0"
    CORS_ORIGINS: list[str] = ["http://localhost:8000", "http://127.0.0.1:8000"]

    # Primary DB is PostgreSQL per docs/02-system-architecture.md.
    # For local dev/tests without Postgres, override with sqlite+aiosqlite:///...
    DATABASE_URL: str = "postgresql+asyncpg://veinvision:veinvision@localhost:5432/veinvision"

    # Object storage directory (local adapter)
    STORAGE_DIR: Path = Path("./storage_data")

    # Agent 1 limits per docs/agents/01-image-acquisition-agent.md & docs/06-api-design.md
    MAX_FRAME_BYTES: int = 12 * 1024 * 1024  # 12 MB
    MAX_BURST_FRAMES: int = 8
    MIN_SHORT_SIDE: int = 480
    MIN_LONG_SIDE: int = 640
    MAX_DIMENSION: int = 8192
    MAX_DECOMPRESSION_RATIO: int = 100  # decoded pixels per compressed byte
    MAX_TRAILING_BYTES: int = 65536  # 64 KB cap for trailing data after EOF marker (polyglot defense)

    RETENTION_DAYS: int = 30
    SESSION_TTL_HOURS: int = 24
    RATE_LIMIT_PER_MIN: int = 60

    # Consent text version shown to users (hashed on session creation)
    CONSENT_TEXT_VERSION: str = "v1.0"


settings = Settings()
