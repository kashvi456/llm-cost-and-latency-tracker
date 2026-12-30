"""The core service: call a provider, retry transient failures, measure, price and record.

Design rules:
- Every call produces exactly one record, success or failure.
- A failure to write the record is logged but never breaks the caller.
- API keys are passed to the provider only; they are never stored or logged.
"""

import logging
import time
from collections.abc import Callable

from llm_tracker.config import Settings
from llm_tracker.errors import ProviderError
from llm_tracker.models import (
    CompletionOutcome,
    CompletionRequest,
    ProviderResponse,
    RequestRecord,
)
from llm_tracker.pricing import PricingTable
from llm_tracker.providers import get_provider
from llm_tracker.providers.base import LLMProvider
from llm_tracker.storage import Storage

log = logging.getLogger("llm_tracker")

ProviderFactory = Callable[[str, Settings, str | None], LLMProvider]


class LLMTracker:
    def __init__(
        self,
        storage: Storage,
        pricing: PricingTable,
        settings: Settings,
        *,
        provider_factory: ProviderFactory = get_provider,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.storage = storage
        self.pricing = pricing
        self.settings = settings
        self._factory = provider_factory
        self._sleep = sleep

    def complete(
        self,
        provider_name: str,
        request: CompletionRequest,
        api_key: str | None = None,
    ) -> CompletionOutcome:
        if len(request.prompt) > self.settings.max_prompt_chars:
            raise ValueError(f"Prompt exceeds {self.settings.max_prompt_chars} characters")

        started = time.perf_counter()
        response: ProviderResponse | None = None
        error: ProviderError | None = None
        attempts = 0

        try:
            provider = self._factory(provider_name, self.settings, api_key)
        except ProviderError as exc:
            provider, error = None, exc

        if provider is not None:
            try:
                response, error, attempts = self._call_with_retries(provider, request)
            finally:
                close = getattr(provider, "close", None)
                if close:
                    close()

        latency_ms = (time.perf_counter() - started) * 1000
        return self._record(provider_name, request, response, error, attempts, latency_ms)

    def _call_with_retries(
        self, provider: LLMProvider, request: CompletionRequest
    ) -> tuple[ProviderResponse | None, ProviderError | None, int]:
        attempts = 0
        while True:
            attempts += 1
            try:
                return provider.complete(request), None, attempts
            except ProviderError as exc:
                if not exc.retryable or attempts >= self.settings.max_attempts:
                    return None, exc, attempts
                self._sleep(self.settings.backoff_base_s * (2 ** (attempts - 1)))
            except Exception:
                log.exception("Unexpected error from provider")
                return (
                    None,
                    ProviderError("internal_error", "Unexpected error calling provider"),
                    attempts,
                )

    def _record(
        self,
        provider_name: str,
        request: CompletionRequest,
        response: ProviderResponse | None,
        error: ProviderError | None,
        attempts: int,
        latency_ms: float,
    ) -> CompletionOutcome:
        store = self.settings.store_prompts
        if response is not None:
            prompt_t = response.prompt_tokens
            completion_t = response.completion_tokens
            cached_t = response.cached_tokens
            text: str | None = response.text
            status, error_type, error_message = "success", None, None
            stored_response = text if store else None
        else:
            prompt_t = completion_t = cached_t = 0
            text = None
            status = "error"
            error_type = error.kind if error else "unknown"
            error_message = error.message if error else "Unknown error"
            stored_response = f"[{error_type}] {error_message}"

        record = RequestRecord(
            request_id=RequestRecord.new_id(),
            created_at=RequestRecord.now_iso(),
            provider=provider_name,
            model=request.model,
            status=status,
            error_type=error_type,
            attempts=attempts,
            prompt_tokens=prompt_t,
            completion_tokens=completion_t,
            cached_tokens=cached_t,
            total_tokens=prompt_t + completion_t,
            latency_ms=round(latency_ms, 3),
            cost_usd=self.pricing.cost(
                provider_name, request.model, prompt_t, completion_t, cached_t
            ),
            pricing_known=self.pricing.get(provider_name, request.model) is not None,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            prompt=request.prompt if store else None,
            response=stored_response,
        )
        self._persist(record)
        log.info(
            "llm_request request_id=%s provider=%s model=%s status=%s attempts=%d latency_ms=%.1f",
            record.request_id,
            provider_name,
            request.model,
            status,
            attempts,
            latency_ms,
        )
        return CompletionOutcome(record=record, text=text, error_message=error_message)

    def _persist(self, record: RequestRecord) -> None:
        try:
            self.storage.insert(record)
        except Exception:
            log.exception("Failed to persist request %s", record.request_id)
