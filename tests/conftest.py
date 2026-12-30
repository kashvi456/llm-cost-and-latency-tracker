from pathlib import Path

import pytest

from llm_tracker.config import Settings
from llm_tracker.models import ProviderResponse
from llm_tracker.providers.base import LLMProvider

ROOT = Path(__file__).resolve().parents[1]


class FakeProvider(LLMProvider):
    """Stands in for a real provider in API tests. Never touches the network."""

    name = "fake"

    def complete(self, request):
        return ProviderResponse(text="fake reply", prompt_tokens=10, completion_tokens=5)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        db_path=str(tmp_path / "test.db"),
        pricing_file=str(ROOT / "pricing.json"),
        backoff_base_s=0.0,
        max_attempts=3,
        api_rate_limit_per_minute=1000,
    )


@pytest.fixture
def fake_factory():
    return lambda name, settings, api_key: FakeProvider()