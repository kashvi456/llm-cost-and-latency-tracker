import httpx
import pytest

from llm_tracker.errors import ProviderError
from llm_tracker.models import CompletionRequest
from llm_tracker.providers.openai_compatible import OpenAICompatibleProvider
from llm_tracker.providers.anthropic import AnthropicProvider

REQ = CompletionRequest(prompt="hi", model="m", max_tokens=10)
OK_BODY = {
    "choices": [{"message": {"content": "hello"}}],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}


def provider_with(handler):
    return OpenAICompatibleProvider(
        name="test",
        base_url="https://example.test/v1",
        api_key="secret-key",
        timeout=5,
        transport=httpx.MockTransport(handler),
    )

def test_anthropic_parses_text_and_cache_tokens():
    body = {
        "content": [{"type": "text", "text": "hello"}],
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 4},
    }
    provider = AnthropicProvider("key", 5, httpx.MockTransport(respond(200, body)))
    resp = provider.complete(REQ)
    assert resp.text == "hello"
    assert resp.prompt_tokens == 14  # 10 uncached + 4 cached
    assert resp.cached_tokens == 4


def respond(status, body=None):
    return lambda request: httpx.Response(status, json=body or {})


def test_parses_success_and_usage():
    resp = provider_with(respond(200, OK_BODY)).complete(REQ)
    assert resp.text == "hello"
    assert (resp.prompt_tokens, resp.completion_tokens, resp.cached_tokens) == (10, 5, 4)


def test_sends_bearer_token_and_payload():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        seen["body"] = request.read().decode()
        return httpx.Response(200, json=OK_BODY)

    provider_with(handler).complete(REQ)
    assert seen["auth"] == "Bearer secret-key"
    assert '"max_tokens":10' in seen["body"]


@pytest.mark.parametrize(
    "status,kind,retryable",
    [
        (429, "rate_limited", True),
        (500, "server_error", True),
        (401, "auth", False),
        (400, "bad_request", False),
    ],
)
def test_http_errors_are_classified(status, kind, retryable):
    with pytest.raises(ProviderError) as info:
        provider_with(respond(status)).complete(REQ)
    assert info.value.kind == kind
    assert info.value.retryable is retryable


def test_timeout_is_retryable():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ProviderError) as info:
        provider_with(handler).complete(REQ)
    assert info.value.kind == "timeout"
    assert info.value.retryable


def test_unexpected_body_is_invalid_response():
    with pytest.raises(ProviderError) as info:
        provider_with(respond(200, {"nope": True})).complete(REQ)
    assert info.value.kind == "invalid_response"


def test_missing_key_fails_fast():
    with pytest.raises(ProviderError) as info:
        OpenAICompatibleProvider("x", "https://example.test", None, 5)
    assert info.value.kind == "auth"
