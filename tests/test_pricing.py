import json

import pytest

from llm_tracker.pricing import PricingTable


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "pricing.json"
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "acme": {
                        "plain": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
                        "cached": {
                            "input_per_mtok": 1.0,
                            "output_per_mtok": 2.0,
                            "cached_input_per_mtok": 0.1,
                        },
                    }
                }
            }
        )
    )
    return PricingTable.load(path)


def test_cost_uses_input_and_output_rates(table):
    # 1M input at $1 plus 500k output at $2 = $2.00
    assert table.cost("acme", "plain", 1_000_000, 500_000) == pytest.approx(2.0)


def test_cached_tokens_use_cached_rate(table):
    # 1M prompt tokens, 1M of them cached at $0.10, plus no output
    assert table.cost("acme", "cached", 1_000_000, 0, cached_tokens=1_000_000) == pytest.approx(0.1)


def test_cached_tokens_are_clamped_to_prompt_size(table):
    assert table.cost("acme", "cached", 100, 0, cached_tokens=999) == pytest.approx(100 * 0.1 / 1e6)


def test_unknown_model_returns_none(table):
    assert table.cost("acme", "does-not-exist", 10, 10) is None
    assert table.get("acme", "does-not-exist") is None
