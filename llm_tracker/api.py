"""FastAPI service: programmatic access to tracked completions and metrics.

Run locally:  uvicorn llm_tracker.api:create_app --factory --reload
Docs:         http://localhost:8000/docs
"""

import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from llm_tracker.config import Settings, get_settings
from llm_tracker.models import CompletionRequest, RequestRecord, iso_hours_ago
from llm_tracker.pricing import PricingTable
from llm_tracker.providers import default_model, get_provider
from llm_tracker.stats import summarize
from llm_tracker.storage import Storage
from llm_tracker.tracker import LLMTracker


class CompletionIn(BaseModel):
    provider: Literal["gemini", "groq", "openai", "anthropic"] = "gemini"
    model: str | None = Field(default=None, max_length=100)
    prompt: str = Field(min_length=1, max_length=4000)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0, le=2)


class SlidingWindowLimiter:
    """In-memory per-client limiter.

    State lives in one process, so use a shared store (e.g. Redis) when scaling out.
    """

    def __init__(
        self,
        limit: int,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = self._clock()
        hits = self._hits[key]
        while hits and now - hits[0] > self.window_s:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


ERROR_STATUS = {"auth": 401, "bad_request": 400}


def _metrics(record: RequestRecord) -> dict:
    return {
        "provider": record.provider,
        "model": record.model,
        "status": record.status,
        "error_type": record.error_type,
        "attempts": record.attempts,
        "latency_ms": record.latency_ms,
        "prompt_tokens": record.prompt_tokens,
        "completion_tokens": record.completion_tokens,
        "cached_tokens": record.cached_tokens,
        "total_tokens": record.total_tokens,
        "cost_usd": record.cost_usd,
        "pricing_known": record.pricing_known,
        "created_at": record.created_at,
    }


def create_app(settings: Settings | None = None, provider_factory=get_provider) -> FastAPI:
    settings = settings or get_settings()
    storage = Storage(settings.db_path)
    tracker = LLMTracker(
        storage,
        PricingTable.load(settings.pricing_file),
        settings,
        provider_factory=provider_factory,
    )
    limiter = SlidingWindowLimiter(settings.api_rate_limit_per_minute)

    app = FastAPI(
        title="LLM Cost & Latency Tracker",
        version="1.0.0",
        description="Run tracked LLM completions and query latency, token and cost metrics.",
    )

    @app.get("/health", tags=["ops"])
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/v1/completions", tags=["completions"])
    def create_completion(
        body: CompletionIn,
        request: Request,
        x_provider_api_key: str | None = Header(default=None),
    ) -> dict:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")

        completion_request = CompletionRequest(
            prompt=body.prompt,
            model=body.model or default_model(body.provider),
            max_tokens=min(body.max_tokens, settings.max_output_tokens),
            temperature=body.temperature,
        )
        outcome = tracker.complete(body.provider, completion_request, api_key=x_provider_api_key)
        record = outcome.record

        if not outcome.ok:
            raise HTTPException(
                status_code=ERROR_STATUS.get(record.error_type or "", 502),
                detail={
                    "request_id": record.request_id,
                    "error_type": record.error_type,
                    "message": outcome.error_message,
                },
            )
        return {"request_id": record.request_id, "text": outcome.text, "metrics": _metrics(record)}

    @app.get("/v1/metrics/summary", tags=["metrics"])
    def metrics_summary(hours: float = Query(default=24, gt=0, le=24 * 90)) -> dict:
        rows = storage.fetch_since(iso_hours_ago(hours))
        return {"window_hours": hours, **asdict(summarize(rows))}

    @app.get("/v1/requests", tags=["metrics"])
    def list_requests(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict]:
        rows = storage.list_requests(limit=limit, offset=offset)
        for row in rows:
            row.pop("prompt", None)
            row.pop("response", None)
        return rows

    @app.get("/v1/requests/{request_id}", tags=["metrics"])
    def get_request(request_id: str) -> dict:
        row = storage.get_request(request_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Request not found")
        return row

    return app
