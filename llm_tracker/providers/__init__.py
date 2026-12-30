"""Provider registry. Add a new provider by writing an adapter and registering it here."""

from llm_tracker.config import Settings
from llm_tracker.errors import ProviderError
from llm_tracker.providers.base import LLMProvider
from llm_tracker.providers.openai_compatible import (
    BASE_URLS,
    DEFAULT_MODELS,
    OpenAICompatibleProvider,
)

PROVIDER_NAMES: tuple[str, ...] = (*BASE_URLS.keys())


def get_provider(
    name: str,
    settings: Settings,
    api_key: str | None = None,
    transport=None,
) -> LLMProvider:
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
