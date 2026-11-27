"""Central settings, overridable via environment variables prefixed MACROPULSE_."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MACROPULSE_", env_file=".env", extra="ignore")

    # Database
    database_url: str = "sqlite+aiosqlite:///./data/macropulse.db"

    # External FX API
    fx_api_base_url: str = "https://api.frankfurter.app"
    base_currency: str = "USD"

    # HTTP resilience
    http_timeout_seconds: float = 5.0
    max_retries: int = 3
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 8.0

    # Circuit breaker
    breaker_failure_threshold: int = 3
    breaker_recovery_seconds: float = 30.0

    # Cache
    cache_ttl_seconds: float = 300.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
