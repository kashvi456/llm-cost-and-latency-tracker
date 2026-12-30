"""Interface every provider adapter implements."""

from abc import ABC, abstractmethod

from llm_tracker.models import CompletionRequest, ProviderResponse


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def complete(self, request: CompletionRequest) -> ProviderResponse:
        """Run one completion. Raise ProviderError on failure."""
