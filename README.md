# LLM Cost & Latency Tracker

Every LLM call is timed, token-counted, priced, and recorded. A dashboard shows what is slow, what is expensive, and what fails, and each request can be inspected down to its prompt and response.

The project has three parts:

- **A tracking library** (`llm_tracker/`) that wraps hosted LLM providers with retries, timing, pricing, and storage.
- **A REST API** (FastAPI) for running tracked completions and querying metrics.
- **A Streamlit dashboard** (`app.py`) for sending prompts and exploring the recorded data.

## Supported providers

| Provider | Default model | Notes |
|---|---|---|
| `gemini` | `gemini-3.5-flash-lite` | Google AI Studio key. Uses Gemini's OpenAI-compatible endpoint. |
| `groq` | `llama-3.1-8b-instant` | Groq API key. |
| `openai` | `gpt-4o-mini` | OpenAI API key. Requires billing to be set up. |
| `anthropic` | `claude-haiku-4-5` | Anthropic API key. Uses the Messages API. |

Model names and prices change often. Check each provider's current model list before relying on a default, and see the Pricing section below.

## Features

- **Reliable calls:** timeouts, and retries with exponential backoff for transient errors only (rate limits, 5xx, timeouts, network). Auth and bad-request errors are not retried.
- **Accurate cost tracking:** input, output, and cached-input tokens are priced separately. A model with no pricing entry is recorded as *unpriced*, never as a silent `$0`.
- **Every request recorded:** successes and failures, with status, error type, attempts, tokens, latency, cost, and optionally the prompt and response.
- **Metrics:** success rate, p50/p95/p99 latency, token totals, and cost by model.
- **Safe for a public sandbox:** prompt and output length limits, per-client rate limiting on the API, and API keys that are never stored or logged.
- **Ops basics:** versioned SQLite migrations, structured log lines, a non-root Docker user, CI with lint and tests, and an automated test suite.

## Architecture

```
  browser -> Streamlit (app.py) ----+
                                    |        Provider adapters
  client  -> FastAPI (api.py) ------+-->     gemini / groq / openai
                                    |        (openai_compatible.py)
                                    |        anthropic (anthropic.py)
                                    v                |
                        LLMTracker (tracker.py)  <---+
                        retries, timing, pricing, record building
                              |                 |
                              v                 v
                        Storage (SQLite)    PricingTable (pricing.json)
                              ^
                              | read-only queries
                        stats.py (percentiles, summaries)
```

The tracker is the only component that writes request records. The dashboard and the API read them.

## Quickstart (local)

Requirements: Python 3.10 or newer. Python 3.12 is recommended, because the Docker image and CI use it.

```bash
git clone https://github.com/<your-username>/llm-meter.git
cd llm-meter

python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt

python -m pytest
ruff check .
```

Start the dashboard:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501. In the sidebar, choose a provider, paste an API key, and send a prompt. Use **Seed demo data** to fill the Dashboard tab with synthetic rows without calling any provider.

Start the API in a second terminal:

```bash
uvicorn llm_tracker.api:create_app --factory --reload
```

Interactive API docs are at http://localhost:8000/docs.

Optional: copy the settings template and adjust it.

```bash
cp .env.example .env
```

## Quickstart (Docker)

```bash
docker compose up --build -d
docker compose ps
```

- Dashboard: http://localhost:8501
- API: http://localhost:8000/docs

Both services share one data volume, so requests made through the API appear on the dashboard. Stop them with `docker compose down`.

## Using the API

Send the key in the `X-Provider-API-Key` header. The key is used for that request only.

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "content-type: application/json" \
  -H "X-Provider-API-Key: $GEMINI_API_KEY" \
  -d '{"prompt": "What is p95 latency?", "provider": "gemini"}'
```

Without a key, the request returns `401` and is still recorded as an `auth` error.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/v1/completions` | Run and record a completion. Returns `200` with text and metrics. Returns `401` for a missing or bad key, `400` for a bad request, `429` when rate-limited, and `502` for upstream failures. |
| `GET` | `/v1/metrics/summary?hours=24` | Requests, success rate, p50/p95/p99 latency, tokens, cost, and unpriced count |
| `GET` | `/v1/requests?limit=50&offset=0` | Recent requests, newest first, without prompt or response text |
| `GET` | `/v1/requests/{request_id}` | One request, including prompt and response if stored |

Failed requests are recorded too. The error response includes the `request_id`, so you can look up exactly what happened.

## Configuration

Settings come from environment variables or `.env`. See `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `DB_PATH` | `data/llm_metrics.db` | SQLite file location |
| `PRICING_FILE` | `pricing.json` | Per-model rates in USD per 1M tokens |
| `STORE_PROMPTS` | `true` | Set to `false` to store metrics only, with no prompt or response text |
| `MAX_PROMPT_CHARS` | `4000` | Maximum prompt length |
| `MAX_OUTPUT_TOKENS` | `512` | Upper bound on output tokens |
| `API_RATE_LIMIT_PER_MINUTE` | `30` | Per-client limit on `POST /v1/completions` |
| `REQUEST_TIMEOUT_S` | `60` | Timeout for each upstream call |
| `MAX_ATTEMPTS` | `3` | Attempts per request, including retries |
| `BACKOFF_BASE_S` | `0.5` | Base delay for exponential backoff |

API keys are not read from the environment. They are supplied per request, from the dashboard sidebar or the API header.

## Data model

Each completion creates one row in `llm_requests` (see `llm_tracker/storage.py`):

`request_id`, `created_at` (UTC), `provider`, `model`, `status` (`success` or `error`), `error_type`, `attempts`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `total_tokens`, `latency_ms`, `cost_usd` (NULL if unpriced), `pricing_known`, `max_tokens`, `temperature`, `prompt`, `response`.

Schema changes are added as new entries in `MIGRATIONS`. Each migration runs once and advances `PRAGMA user_version`.

## Pricing

Rates live in `pricing.json`, in USD per million tokens, keyed by provider and then model. Cached input tokens can have their own rate. A model with no entry is recorded with `pricing_known = false` and no cost.

The rates in this repository are placeholders. Check each provider's pricing page, update the file, and remove the `UNVERIFIED` marker before relying on any cost figure.

## Privacy and security

- API keys are passed to the provider for one request. They are not stored, logged, or included in error messages.
- Set `STORE_PROMPTS=false` to keep only metrics.
- Provider error bodies are not echoed back, because they can contain the prompt.
- The Docker container runs as a non-root user.
- Anyone who can reach the dashboard can send requests using their own keys. The app has no login, so do not treat it as private.
- Requests sent with a key pass through this server on the way to the provider. Use a throwaway key when testing.

## Limitations

- **SQLite is single-node.** It suits one app instance. Several writers across machines need Postgres.
- **The rate limiter is in-memory and per process.** Running several workers needs a shared store such as Redis.
- **The API has no authentication.** Add API keys or OAuth before exposing it to real users.
- **Costs use floats.** For billing-grade accuracy, switch to `Decimal`.
- **Latency is total wall-clock time, including retries.** Time to first token is not measured, because streaming is not implemented.
- **Anthropic cache-write tokens are not priced.** Costs can be slightly low when prompt caching is used.
- **Percentiles are computed in Python** over the selected window. That is fine for thousands of rows, not millions.

## Roadmap

- Streaming responses with time-to-first-token metrics
- Postgres backend and a migration path
- OpenTelemetry export using the GenAI semantic conventions
- Alerts when p95 latency or daily cost passes a threshold
- Per-user or per-feature cost attribution through tags

## Project structure

```
llm-meter/
├── app.py                          # Streamlit dashboard
├── llm_tracker/
│   ├── api.py                      # FastAPI app factory and routes
│   ├── config.py                   # Settings from env vars or .env
│   ├── errors.py                   # ProviderError
│   ├── models.py                   # Request, response, and record dataclasses
│   ├── pricing.py                  # Loads pricing.json and computes cost
│   ├── stats.py                    # Percentiles and summaries
│   ├── storage.py                  # SQLite storage and migrations
│   ├── tracker.py                  # Core service: call, retry, time, price, record
│   └── providers/
│       ├── __init__.py             # Provider registry
│       ├── base.py                 # Provider interface
│       ├── openai_compatible.py    # Gemini, Groq, OpenAI
│       └── anthropic.py            # Anthropic Messages API
├── tests/                          # Unit, provider, tracker, and API tests
├── pricing.json
├── requirements.txt                # Pinned runtime dependencies
├── requirements-dev.txt            # Adds pytest and ruff
├── pyproject.toml                  # Ruff and pytest configuration
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── .github/workflows/ci.yml        # Lint and tests on every push
```

## Testing

```bash
python -m pytest     # no network access required
ruff check .         # lint
```

Provider tests use `httpx.MockTransport`, so they never call a real API. Tracker tests inject a scripted provider, so retry and failure behavior is tested deterministically. The Streamlit layer is verified manually.

## License

MIT. See `LICENSE`.