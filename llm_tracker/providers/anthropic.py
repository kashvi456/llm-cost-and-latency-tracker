"""Adapter for the Anthropic Messages API."""

import httpx

from llm_tracker.errors import ProviderError
from llm_tracker.models import CompletionRequest, ProviderResponse
from llm_tracker.providers.base import LLMProvider

BASE_URL = "https://api.anthropic.com"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-haiku-4-5"  # check Anthropic's model list before deploying


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str | None, timeout: float, transport=None) -> None:
        if not api_key:
            raise ProviderError("auth", "An API key is required for anthropic.", status_code=401)
        self._client = httpx.Client(
            base_url=BASE_URL,
            timeout=timeout,
            transport=transport,
            headers={
                "x-api-key": api_key,
                "anthropic-version": API_VERSION,
                "content-type": "application/json",
            },
        )

    def complete(self, request: CompletionRequest) -> ProviderResponse:
        payload = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            # Anthropic accepts temperature 0-1; the app slider goes to 2.
            "temperature": min(request.temperature, 1.0),
            "messages": [{"role": "user", "content": request.prompt}],
        }
        try:
            resp = self._client.post("/v1/messages", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout", "The provider request timed out", True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError("network", "Network error contacting anthropic", True) from exc

        status = resp.status_code
        if status == 429:
            raise ProviderError("rate_limited", "Provider rate limit reached", True, status)
        if status in (401, 403):
            raise ProviderError("auth", "The provider rejected the API key", False, status)
        if status >= 500:  # includes 529 "overloaded"
            raise ProviderError("server_error", f"Provider returned HTTP {status}", True, status)
        if status >= 400:
            raise ProviderError(
                "bad_request", f"Provider rejected the request (HTTP {status})", False, status
            )

        try:
            data = resp.json()
            text = "".join(
                block.get("text", "") for block in data["content"] if block.get("type") == "text"
            )
            usage = data.get("usage") or {}
            uncached = int(usage.get("input_tokens", 0))
            cached = int(usage.get("cache_read_input_tokens", 0) or 0)
            # Anthropic reports uncached input separately from cache reads. Add them together
            # so prompt_tokens matches the OpenAI convention the pricing code expects.
            return ProviderResponse(
                text=text,
                prompt_tokens=uncached + cached,
                completion_tokens=int(usage.get("output_tokens", 0)),
                cached_tokens=cached,
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError(
                "invalid_response", "Provider returned an unexpected response"
            ) from exc

    def close(self) -> None:
        self._client.close()