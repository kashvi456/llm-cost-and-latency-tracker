import pytest

from llm_tracker.stats import percentile, summarize


def test_percentile_handles_empty_and_single():
    assert percentile([], 50) is None
    assert percentile([7], 95) == 7.0


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_summarize_empty():
    s = summarize([])
    assert s.requests == 0
    assert s.success_rate is None


def test_summarize_mixed_rows():
    rows = [
        {
            "status": "success",
            "latency_ms": 100,
            "total_tokens": 10,
            "cached_tokens": 4,
            "cost_usd": 0.5,
            "pricing_known": True,
        },
        {
            "status": "error",
            "latency_ms": 300,
            "total_tokens": 0,
            "cached_tokens": 0,
            "cost_usd": 0.0,
            "pricing_known": True,
        },
        {
            "status": "success",
            "latency_ms": 200,
            "total_tokens": 20,
            "cached_tokens": 0,
            "cost_usd": None,
            "pricing_known": False,
        },
    ]
    s = summarize(rows)
    assert s.requests == 3
    assert s.successes == 2
    assert s.errors == 1
    assert s.success_rate == pytest.approx(2 / 3)
    assert s.avg_latency_ms == pytest.approx(200)
    assert s.total_tokens == 30
    assert s.cached_tokens == 4
    assert s.total_cost_usd == pytest.approx(0.5)
    assert s.unpriced_requests == 1
