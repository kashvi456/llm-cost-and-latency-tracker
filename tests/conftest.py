from pathlib import Path

import pytest

from llm_tracker.config import Settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Deterministic settings: no latency, no simulated errors, no retry delay."""
    return Settings(
        _env_file=None,
        db_path=str(tmp_path / "test.db"),
        pricing_file=str(ROOT / "pricing.json"),
        mock_min_latency_ms=0,
        mock_max_latency_ms=0,
        mock_error_rate=0.0,
        backoff_base_s=0.0,
        max_attempts=3,
        api_rate_limit_per_minute=1000,
    )
