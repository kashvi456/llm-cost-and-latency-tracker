"""Pure functions that turn request rows into summary numbers."""

import math
from dataclasses import dataclass


def percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile (pct in 0-100). Returns None for no data."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * pct / 100
    low, high = math.floor(rank), math.ceil(rank)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))


@dataclass(frozen=True)
class Summary:
    requests: int
    successes: int
    errors: int
    success_rate: float | None
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    avg_latency_ms: float | None
    total_tokens: int
    cached_tokens: int
    total_cost_usd: float
    unpriced_requests: int


def summarize(rows: list[dict]) -> Summary:
    """Summarise request rows. Latency percentiles include errored requests."""
    if not rows:
        return Summary(0, 0, 0, None, None, None, None, None, 0, 0, 0.0, 0)

    latencies = [float(r["latency_ms"]) for r in rows]
    successes = sum(1 for r in rows if r["status"] == "success")
    costs = [float(r["cost_usd"]) for r in rows if r["cost_usd"] is not None]

    return Summary(
        requests=len(rows),
        successes=successes,
        errors=len(rows) - successes,
        success_rate=successes / len(rows),
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        p99_ms=percentile(latencies, 99),
        avg_latency_ms=sum(latencies) / len(latencies),
        total_tokens=sum(int(r["total_tokens"]) for r in rows),
        cached_tokens=sum(int(r["cached_tokens"]) for r in rows),
        total_cost_usd=sum(costs),
        unpriced_requests=sum(1 for r in rows if not r["pricing_known"]),
    )
