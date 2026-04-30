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

    # Phase 0: shared-secret header validated on every /internal/* request.
    # Optional in scaffolding so the /healthz route boots without env config.
    internal_api_secret: str | None = Field(default=None)

    # Bound by Phase 1+ but declared here for forward-compat clarity.
    upstash_redis_rest_url: str | None = Field(default=None)
    upstash_redis_rest_token: str | None = Field(default=None)


_settings: Settings | None = None


def get_settings() -> Settings:
    """Lazy singleton. Tests override via dependency injection rather than mutation."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
