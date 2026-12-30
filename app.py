"""Streamlit sandbox: send tracked requests to real providers and explore the metrics."""

import random
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from llm_tracker.config import get_settings
from llm_tracker.models import CompletionRequest, RequestRecord, iso_hours_ago
from llm_tracker.pricing import PricingTable
from llm_tracker.providers import PROVIDER_NAMES, default_model
from llm_tracker.stats import summarize
from llm_tracker.storage import Storage
from llm_tracker.tracker import LLMTracker

st.set_page_config(page_title="LLM Cost & Latency Tracker", page_icon="📊", layout="wide")

WINDOWS = {1: "Last hour", 24: "Last 24 hours", 168: "Last 7 days", 720: "Last 30 days"}
DEMO_PROMPTS = [
    "Summarise the main causes of inflation in two sentences.",
    "Explain the difference between latency and throughput.",
    "List three risks of deploying a model without monitoring.",
    "What is the purpose of retrying with exponential backoff?",
]


@st.cache_resource
def services():
    settings = get_settings()
    storage = Storage(settings.db_path)
    tracker = LLMTracker(storage, PricingTable.load(settings.pricing_file), settings)
    return settings, storage, tracker


@st.cache_data(ttl=5, show_spinner=False)
def load_rows(_storage, hours: int, version: int) -> list[dict]:
    # `version` is deliberately not underscored: changing it busts the cache.
    return _storage.fetch_since(iso_hours_ago(hours))


def seed_demo_data(storage: Storage, count: int = 50) -> None:
    """Insert synthetic rows spread over the last 24 hours. No provider is called."""
    rng = random.Random()
    now = datetime.now(timezone.utc)
    for _ in range(count):
        failed = rng.random() < 0.05
        prompt_tokens = 0 if failed else rng.randint(20, 400)
        completion_tokens = 0 if failed else rng.randint(40, 300)
        created = now - timedelta(minutes=rng.uniform(0, 24 * 60))
        storage.insert(
            RequestRecord(
                request_id=RequestRecord.new_id(),
                created_at=created.isoformat(timespec="milliseconds"),
                provider="demo",
                model="demo-model",
                status="error" if failed else "success",
                error_type="server_error" if failed else None,
                attempts=3 if failed else 1,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=0,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=round(rng.lognormvariate(5.5, 0.4), 3),  # median about 245 ms
                cost_usd=None,
                pricing_known=False,
                max_tokens=256,
                temperature=0.7,
                prompt="[demo data] " + rng.choice(DEMO_PROMPTS),
                response=(
                    "[demo data] synthetic row" if not failed else "[server_error] demo failure"
                ),
            )
        )


def ms(value: float | None) -> str:
    return f"{value:,.0f} ms" if value is not None else "—"


def pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "—"


settings, storage, tracker = services()
st.session_state.setdefault("data_version", 0)

st.title("📊 LLM Cost & Latency Tracker")
st.caption(
    "Send a prompt to a real model and see its latency, tokens and cost. "
    "Your API key is used for one request and never stored or logged."
)

with st.sidebar:
    st.header("Request settings")
    provider = st.selectbox("Provider", PROVIDER_NAMES, index=0)
    model = st.text_input("Model", value=default_model(provider), key=f"model_{provider}")
    api_key = st.text_input(
        "Your API key",
        type="password",
        help="Used for this request only. It is not stored or logged.",
    )
    max_tokens = st.slider("Max output tokens", 16, settings.max_output_tokens, 256)
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)

    st.divider()
    st.caption("Dashboard only: fills the charts with synthetic rows. No provider is called.")
    if st.button("Seed demo data"):
        seed_demo_data(storage)
        st.session_state.data_version += 1
        st.success("Demo data added. Open the Dashboard tab.")

tab_try, tab_dash = st.tabs(["Try it", "Dashboard"])

with tab_try:
    prompt = st.text_area(
        "Prompt",
        height=150,
        max_chars=settings.max_prompt_chars,
        placeholder="Ask anything. Every request is tracked.",
    )
    run = st.button("Run request", type="primary", disabled=not prompt.strip())

    if run:
        if not api_key.strip():
            st.error(f"Enter an API key for {provider} to run a request.")
        else:
            request = CompletionRequest(
                prompt=prompt.strip(),
                model=model.strip() or default_model(provider),
                max_tokens=max_tokens,
                temperature=temperature,
            )
            with st.spinner("Calling model..."):
                outcome = tracker.complete(provider, request, api_key=api_key.strip())
            st.session_state.data_version += 1

            record = outcome.record
            if outcome.ok:
                st.success("Request succeeded and was recorded.")
                st.markdown(outcome.text or "")
            else:
                st.error(f"Request failed ({record.error_type}): {outcome.error_message}")

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Latency", ms(record.latency_ms))
            c2.metric("Tokens in / out", f"{record.prompt_tokens} / {record.completion_tokens}")
            c3.metric(
                "Cost (USD)",
                f"${record.cost_usd:.6f}" if record.cost_usd is not None else "Unpriced",
            )
            c4.metric("Attempts", record.attempts)
            c5.metric("Status", record.status)

with tab_dash:
    controls = st.columns([3, 1])
    hours = controls[0].selectbox("Time window", list(WINDOWS), index=1, format_func=WINDOWS.get)
    if controls[1].button("Refresh"):
        st.session_state.data_version += 1

    rows = load_rows(storage, hours, st.session_state.data_version)
    if not rows:
        st.info(
            "No requests in this window yet. Run one in the Try it tab, "
            "or seed demo data from the sidebar."
        )
    else:
        summary = summarize(rows)
        df = pd.DataFrame(rows)
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True)

        k = st.columns(6)
        k[0].metric("Requests", f"{summary.requests:,}")
        k[1].metric("Success rate", pct(summary.success_rate))
        k[2].metric("p50 latency", ms(summary.p50_ms))
        k[3].metric("p95 latency", ms(summary.p95_ms))
        k[4].metric("Total tokens", f"{summary.total_tokens:,}")
        k[5].metric(
            "Priced cost (USD)",
            f"${summary.total_cost_usd:.6f}",
            help=(
                f"{summary.unpriced_requests} request(s) use a model with no "
                "pricing entry and are excluded."
            ),
        )

        st.subheader("Latency over time")
        st.line_chart(df.set_index("created_at")["latency_ms"])

        left, right = st.columns(2)
        with left:
            st.subheader("Requests by model")
            st.bar_chart(df.groupby("model").size())
        with right:
            st.subheader("Priced cost by model")
            priced = df[df["cost_usd"].notna()]
            if priced.empty:
                st.caption("No priced requests yet.")
            else:
                st.bar_chart(priced.groupby("model")["cost_usd"].sum())

        columns = [
            "id", "created_at", "provider", "model", "status", "error_type", "attempts",
            "latency_ms", "prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd",
        ]

        st.subheader("🐌 Slowest requests")
        st.dataframe(df.nlargest(10, "latency_ms")[columns], hide_index=True)

        st.subheader("Request history")
        st.dataframe(df.sort_values("id", ascending=False)[columns], hide_index=True)

        st.subheader("Inspect a request")
        chosen = st.selectbox(
            "Request id",
            options=df.sort_values("id", ascending=False)["id"].tolist(),
            format_func=lambda i: f"#{i}",
        )
        detail = df[df["id"] == chosen].iloc[0]
        st.markdown("**Prompt**")
        st.code(detail["prompt"] or "(not stored: prompt storage is disabled)", language=None)
        st.markdown("**Response**")
        st.code(detail["response"] or "(not stored)", language=None)