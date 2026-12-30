from fastapi.testclient import TestClient

from llm_tracker.api import SlidingWindowLimiter, create_app


def client_for(settings):
    return TestClient(create_app(settings))


def test_health(settings):
    assert client_for(settings).get("/health").json() == {"status": "ok"}


def test_mock_completion_returns_text_and_metrics(settings):
    client = client_for(settings)
    resp = client.post("/v1/completions", json={"prompt": "hello there"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"]
    assert body["metrics"]["status"] == "success"
    assert body["metrics"]["provider"] == "mock"


def test_prompt_too_long_is_rejected(settings):
    resp = client_for(settings).post("/v1/completions", json={"prompt": "x" * 5000})
    assert resp.status_code == 422


def test_unknown_provider_is_rejected(settings):
    resp = client_for(settings).post("/v1/completions", json={"prompt": "hi", "provider": "nope"})
    assert resp.status_code == 422


def test_hosted_provider_without_key_returns_401(settings):
    resp = client_for(settings).post("/v1/completions", json={"prompt": "hi", "provider": "groq"})
    assert resp.status_code == 401
    assert resp.json()["detail"]["error_type"] == "auth"


def test_summary_and_listing_reflect_requests(settings):
    client = client_for(settings)
    for _ in range(3):
        client.post("/v1/completions", json={"prompt": "hello"})

    summary = client.get("/v1/metrics/summary", params={"hours": 1}).json()
    assert summary["requests"] == 3

    listing = client.get("/v1/requests", params={"limit": 2}).json()
    assert len(listing) == 2
    assert "prompt" not in listing[0]  # listings omit prompt text


def test_request_lookup_and_404(settings):
    client = client_for(settings)
    request_id = client.post("/v1/completions", json={"prompt": "hi"}).json()["request_id"]
    assert client.get(f"/v1/requests/{request_id}").json()["prompt"] == "hi"
    assert client.get("/v1/requests/does-not-exist").status_code == 404


def test_rate_limit_returns_429(settings):
    limited = settings.model_copy(update={"api_rate_limit_per_minute": 2})
    client = client_for(limited)
    codes = [client.post("/v1/completions", json={"prompt": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_sliding_window_recovers_after_window():
    now = [0.0]
    limiter = SlidingWindowLimiter(limit=1, window_s=60, clock=lambda: now[0])
    assert limiter.allow("ip")
    assert not limiter.allow("ip")
    now[0] = 61
    assert limiter.allow("ip")
