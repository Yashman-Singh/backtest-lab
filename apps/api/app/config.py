"""Settings loaded from environment, validated by Pydantic.

Phase 0 only declares the bare minimum needed for the hello-world `/healthz`
route. Each phase appends new fields here as integrations come online.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Shared-secret header validated on every /internal/* request. Optional
    # so /healthz boots without env config; the middleware fails closed (503)
    # if the header is required but the secret is unset on the server side.
    internal_api_secret: str | None = Field(default=None)

    # L2 cache backend. When unset, ParquetCache degrades to L1-only.
    upstash_redis_rest_url: str | None = Field(default=None)
    upstash_redis_rest_token: str | None = Field(default=None)

    # Risk-free rate source (10Y Treasury via FRED). When unset, Sharpe falls
    # back to a 0% risk-free rate.
    fred_api_key: str | None = Field(default=None)

    # LLM client. Phase 2 needs this; Phase 1 runner does not invoke Anthropic.
    anthropic_api_key: str | None = Field(default=None)


_settings: Settings | None = None


def get_settings() -> Settings:
    """Lazy singleton. Tests override via dependency injection rather than mutation."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Tests call this to drop the singleton so the next `get_settings()` call
    re-reads the (monkeypatched) environment.
    """
    global _settings
    _settings = None
