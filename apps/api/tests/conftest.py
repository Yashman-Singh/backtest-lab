"""Shared fixtures.

The Phase 1 yfinance cache test patches `yf.download` directly rather than
spinning up fakeredis, because Upstash REST is HTTP-based and fakeredis
emulates RESP — the two don't compose. The cache module's L1-only code
path is exercised by simply leaving `UPSTASH_REDIS_REST_URL` unset, which
is the default in tests.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from app.config import get_settings, reset_settings


def _disable_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop pydantic-settings from loading the developer's local `.env`. Tests
    must specify every env var explicitly via monkeypatch so the suite is
    hermetic — local secrets in `.env` do not leak in.
    """
    from app.config import Settings

    new_config = dict(Settings.model_config)
    new_config["env_file"] = None
    monkeypatch.setattr(Settings, "model_config", new_config)


@pytest.fixture(autouse=True)
def hermetic_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test gets a fresh `Settings()` and a fully scrubbed env so the
    developer's local `.env` does not bleed into assertions.
    """
    _disable_env_file(monkeypatch)
    for var in (
        "INTERNAL_API_SECRET",
        "UPSTASH_REDIS_REST_URL",
        "UPSTASH_REDIS_REST_TOKEN",
        "FRED_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    reset_settings()
    yield
    reset_settings()


@pytest.fixture
def internal_secret(monkeypatch: pytest.MonkeyPatch) -> str:
    """Set the shared-secret env var for `/internal/*` route tests."""
    secret = "test-secret-do-not-use-in-prod"
    monkeypatch.setenv("INTERNAL_API_SECRET", secret)
    reset_settings()
    _ = get_settings()
    return secret


@pytest.fixture
def no_upstash() -> None:
    """Marker fixture — the autouse `_hermetic_settings` already scrubs the
    Upstash env vars. Tests depending on this fixture document their intent
    explicitly even though no extra setup is required.
    """
    return None


@pytest.fixture
def repo_root() -> str:
    """Absolute path to `apps/api` for grep-based tests."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here)
