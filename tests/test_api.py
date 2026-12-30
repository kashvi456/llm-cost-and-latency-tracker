import pytest
from fastapi.testclient import TestClient

from llm_tracker.api import SlidingWindowLimiter, create_app
from llm_tracker.providers import get_provider


@pytest.fixture
def client(settings, fake_factory):
    return TestClient(create_app(settings, provider_factory=fake_factory))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_completion_returns_text_and_metrics(client):
    resp = client.post("/v1/completions", json={"prompt": "hello", "provider": "groq"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "fake reply"
    assert body["metrics"]["status"] == "success"
    assert body["metrics"]["provider"] == "groq"


def test_prompt_too_long_is_rejected(client):
    assert client.post("/v1/completions", json={"prompt": "x" * 5000}).status_code == 422


def test_unknown_provider_is_rejected(client):
    resp = client.post("/v1/completions", json={"prompt": "hi", "provider": "nope"})
    assert resp.status_code == 422


def test_hosted_provider_without_key_returns_401(settings):
    # Uses the real factory so the missing-key check runs. No network call happens.
    real = TestClient(create_app(settings, provider_factory=get_provider))
    resp = real.post("/v1/completions", json={"prompt": "hi", "provider": "anthropic"})
    assert resp.status_code == 401
    assert resp.json()["detail"]["error_type"] == "auth"


def test_summary_and_listing_reflect_requests(client):
    for _ in range(3):
        client.post("/v1/completions", json={"prompt": "hello"})

    summary = client.get("/v1/metrics/summary", params={"hours": 1}).json()
    assert summary["requests"] == 3

    listing = client.get("/v1/requests", params={"limit": 2}).json()
    assert len(listing) == 2
    assert "prompt" not in listing[0]


def test_request_lookup_and_404(client):
    request_id = client.post("/v1/completions", json={"prompt": "hi"}).json()["request_id"]
    assert client.get(f"/v1/requests/{request_id}").json()["prompt"] == "hi"
    assert client.get("/v1/requests/does-not-exist").status_code == 404


def test_rate_limit_returns_429(settings, fake_factory):
    limited = settings.model_copy(update={"api_rate_limit_per_minute": 2})
    client = TestClient(create_app(limited, provider_factory=fake_factory))
    codes = [client.post("/v1/completions", json={"prompt": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_sliding_window_recovers_after_window():
    now = [0.0]
    limiter = SlidingWindowLimiter(limit=1, window_s=60, clock=lambda: now[0])
    assert limiter.allow("ip")
    assert not limiter.allow("ip")
    now[0] = 61
    assert limiter.allow("ip")