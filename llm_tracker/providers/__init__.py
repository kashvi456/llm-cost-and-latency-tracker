"""Provider registry. Add a provider by writing an adapter and registering it here."""

from llm_tracker.errors import ProviderError
from llm_tracker.providers.anthropic import DEFAULT_MODEL as ANTHROPIC_MODEL
from llm_tracker.providers.anthropic import AnthropicProvider
from llm_tracker.providers.base import LLMProvider
from llm_tracker.providers.openai_compatible import (
    BASE_URLS,
    DEFAULT_MODELS,
    OpenAICompatibleProvider,
)

PROVIDER_NAMES: tuple[str, ...] = ("gemini", "groq", "openai", "anthropic")


def default_model(provider_name: str) -> str:
    if provider_name == "anthropic":
        return ANTHROPIC_MODEL
    return DEFAULT_MODELS[provider_name]


def get_provider(name, settings, api_key=None, transport=None) -> LLMProvider:
    if name == "anthropic":
        return AnthropicProvider(api_key, settings.request_timeout_s, transport)
    if name in BASE_URLS:
        return OpenAICompatibleProvider(
            name=name,
            base_url=BASE_URLS[name],
            api_key=api_key,
            timeout=settings.request_timeout_s,
            transport=transport,
        )
    raise ProviderError("bad_request", f"Unknown provider '{name}'")


__all__ = ["PROVIDER_NAMES", "default_model", "get_provider", "LLMProvider"]