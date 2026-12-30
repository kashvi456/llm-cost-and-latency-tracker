"""Application settings, read from environment variables or a local .env file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    db_path: str = "data/llm_metrics.db"
    pricing_file: str = "pricing.json"

    # Privacy: when False, prompts and successful responses are not stored.
    store_prompts: bool = True

    # Limits that protect a public sandbox from abuse.
    max_prompt_chars: int = Field(default=4000, ge=1, le=50_000)
    max_output_tokens: int = Field(default=512, ge=1, le=4096)
    demo_requests_per_session: int = Field(default=20, ge=0)
    api_rate_limit_per_minute: int = Field(default=30, ge=1)

    # Upstream call behaviour.
    request_timeout_s: float = Field(default=60.0, gt=0)
    max_attempts: int = Field(default=3, ge=1, le=10)
    backoff_base_s: float = Field(default=0.5, ge=0)

    # Mock provider (no API key required).
    mock_error_rate: float = Field(default=0.05, ge=0, le=1)
    mock_min_latency_ms: int = Field(default=80, ge=0)
    mock_max_latency_ms: int = Field(default=600, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
