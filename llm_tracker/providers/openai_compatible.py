"""Adapter for providers that speak the OpenAI chat-completions API (Groq, OpenAI, others)."""

import httpx

from llm_tracker.errors import ProviderError
from llm_tracker.models import CompletionRequest, ProviderResponse
from llm_tracker.providers.base import LLMProvider

BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}

DEFAULT_MODELS: dict[str, str] = {
    "groq": "llama-3.1-8b-instant",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-3.5-flash-lite",
}


class OpenAICompatibleProvider(LLMProvider):
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str | None,
        timeout: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ProviderError("auth", f"An API key is required for {name}.", status_code=401)
        self.name = name
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )

    def complete(self, request: CompletionRequest) -> ProviderResponse:
        payload = {
            "model": request.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        try:
            resp = self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "timeout", "The provider request timed out", retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "network", f"Network error contacting {self.name}", retryable=True
            ) from exc

        status = resp.status_code
        if status == 429:
            raise ProviderError("rate_limited", "Provider rate limit reached", True, status)
        if status in (401, 403):
            raise ProviderError("auth", "The provider rejected the API key", False, status)
        if status >= 500:
            raise ProviderError("server_error", f"Provider returned HTTP {status}", True, status)
        if status >= 400:
            # Do not echo the response body: it may contain the prompt.
            raise ProviderError(
                "bad_request", f"Provider rejected the request (HTTP {status})", False, status
            )

        try:
            data = resp.json()
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            return ProviderResponse(
                text=text,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                cached_tokens=int(details.get("cached_tokens", 0) or 0),
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "invalid_response", "Provider returned an unexpected response"
            ) from exc

    def close(self) -> None:
        self._client.close()
