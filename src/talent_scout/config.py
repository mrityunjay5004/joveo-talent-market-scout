"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Talent Market Scout Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "openai", "groq"] = Field(default="gemini")
    gemini_api_key: str | None = Field(default=None)
    google_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")

    groq_api_key: str | None = Field(default=None)
    groq_model: str = Field(default="llama-3.3-70b-versatile")

    adzuna_app_id: str | None = Field(default=None)
    adzuna_app_key: str | None = Field(default=None)
    adzuna_base_url: str = Field(default="https://api.adzuna.com/v1/api/jobs")

    min_postings_threshold: int = Field(default=10, ge=1)
    batch_size: int = Field(default=200, ge=1, le=200)
    max_fetch_retries: int = Field(default=2, ge=0, le=5)
    request_timeout_seconds: float = Field(default=15.0, gt=0)

    @property
    def effective_gemini_key(self) -> str | None:
        return self.gemini_api_key or self.google_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    env_path = Path(".env")
    if env_path.exists():
        return Settings(_env_file=env_path)
    return Settings()
