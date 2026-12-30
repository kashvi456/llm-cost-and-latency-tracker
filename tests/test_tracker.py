import logging

import pytest

from llm_tracker.errors import ProviderError
from llm_tracker.models import CompletionRequest, ProviderResponse
from llm_tracker.pricing import PricingTable
from llm_tracker.providers.base import LLMProvider
from llm_tracker.storage import Storage
from llm_tracker.tracker import LLMTracker


class ScriptedProvider(LLMProvider):
    """Returns or raises scripted outcomes in order."""

    name = "scripted"

    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def build(settings, outcomes, sleeps=None):
    provider = ScriptedProvider(outcomes)
    storage = Storage(settings.db_path)
    pricing = PricingTable.load(settings.pricing_file)
    sleeps = sleeps if sleeps is not None else []
    tracker = LLMTracker(
        storage,
        pricing,
        settings,
        provider_factory=lambda name, s, key: provider,
        sleep=sleeps.append,
    )
    return tracker, storage, provider, sleeps


def req(model="gpt-4o-mini", prompt="hello world"):
    return CompletionRequest(prompt=prompt, model=model, max_tokens=100)


def test_success_is_recorded_with_cost(settings):
    tracker, storage, _, _ = build(settings, [ProviderResponse("hi", 1_000_000, 500_000, 0)])
    outcome = tracker.complete("openai", req())
    rec = outcome.record

    assert outcome.ok and outcome.text == "hi"
    assert rec.status == "success"
    assert rec.total_tokens == 1_500_000
    assert rec.cost_usd == pytest.approx(0.15 + 0.30)  # $0.15/M in, $0.60/M out
    assert rec.pricing_known is True
    assert storage.get_request(rec.request_id) is not None


def test_retryable_error_then_success(settings):
    sleeps = []
    tracker, _, provider, sleeps = build(
        settings,
        [
            ProviderError("rate_limited", "slow down", retryable=True),
            ProviderResponse("ok", 10, 5, 0),
        ],
        sleeps,
    )
    outcome = tracker.complete("openai", req())
    assert outcome.ok
    assert outcome.record.attempts == 2
    assert provider.calls == 2
    assert len(sleeps) == 1


def test_non_retryable_error_is_not_retried(settings):
    tracker, _, provider, sleeps = build(
        settings, [ProviderError("auth", "bad key", retryable=False)]
    )
    outcome = tracker.complete("openai", req())
    assert not outcome.ok
    assert outcome.record.error_type == "auth"
    assert outcome.record.attempts == 1
    assert provider.calls == 1
    assert sleeps == []


def test_retries_are_capped(settings):
    errors = [ProviderError("timeout", "slow", retryable=True) for _ in range(10)]
    tracker, _, provider, _ = build(settings, errors)
    outcome = tracker.complete("openai", req())
    assert not outcome.ok
    assert outcome.record.attempts == settings.max_attempts
    assert provider.calls == settings.max_attempts


def test_unknown_model_has_no_cost(settings):
    tracker, _, _, _ = build(settings, [ProviderResponse("x", 10, 10, 0)])
    rec = tracker.complete("openai", req(model="mystery-model")).record
    assert rec.pricing_known is False
    assert rec.cost_usd is None


def test_prompts_are_not_stored_when_disabled(settings):
    private = settings.model_copy(update={"store_prompts": False})
    tracker, storage, _, _ = build(private, [ProviderResponse("secret reply", 5, 5, 0)])
    rec = tracker.complete("openai", req(prompt="my private prompt")).record
    stored = storage.get_request(rec.request_id)
    assert stored["prompt"] is None
    assert stored["response"] is None


def test_storage_failure_does_not_break_the_caller(settings, monkeypatch, caplog):
    tracker, storage, _, _ = build(settings, [ProviderResponse("fine", 5, 5, 0)])

    def boom(record):
        raise RuntimeError("disk full")

    monkeypatch.setattr(storage, "insert", boom)
    with caplog.at_level(logging.ERROR, logger="llm_tracker"):
        outcome = tracker.complete("openai", req())
    assert outcome.ok and outcome.text == "fine"
    assert "Failed to persist" in caplog.text


def test_missing_api_key_is_recorded_as_auth_error(settings):
    # Uses the real provider factory: no key means no network call at all.
    storage = Storage(settings.db_path)
    tracker = LLMTracker(storage, PricingTable.load(settings.pricing_file), settings)
    outcome = tracker.complete("groq", req(model="llama-3.1-8b-instant"), api_key=None)
    assert not outcome.ok
    assert outcome.record.error_type == "auth"
    assert outcome.record.attempts == 0


def test_oversized_prompt_is_rejected(settings):
    tracker, _, _, _ = build(settings, [])
    with pytest.raises(ValueError):
        tracker.complete("openai", req(prompt="x" * (settings.max_prompt_chars + 1)))
