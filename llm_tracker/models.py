"""Plain data objects shared by the tracker, storage, API and dashboard."""

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class CompletionRequest:
    prompt: str
    model: str
    max_tokens: int = 256
    temperature: float = 0.7


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0


@dataclass
class RequestRecord:
    """One row in llm_requests: everything we know about a single tracked call."""

    request_id: str
    created_at: str
    provider: str
    model: str
    status: str  # "success" or "error"
    error_type: str | None
    attempts: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float | None
    pricing_known: bool
    max_tokens: int
    temperature: float
    prompt: str | None
    response: str | None
    id: int | None = None

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class CompletionOutcome:
    record: RequestRecord
    text: str | None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.record.status == "success"


def iso_hours_ago(hours: float) -> str:
    """UTC timestamp `hours` in the past, in the same format as stored records."""
    past = datetime.now(timezone.utc) - timedelta(hours=hours)
    return past.isoformat(timespec="milliseconds")
