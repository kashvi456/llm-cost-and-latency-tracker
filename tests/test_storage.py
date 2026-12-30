import sqlite3

from llm_tracker.models import RequestRecord
from llm_tracker.storage import MIGRATIONS, Storage


def make_record(**overrides) -> RequestRecord:
    base = dict(
        request_id=RequestRecord.new_id(),
        created_at=RequestRecord.now_iso(),
        provider="mock",
        model="mock-small",
        status="success",
        error_type=None,
        attempts=1,
        prompt_tokens=10,
        completion_tokens=5,
        cached_tokens=0,
        total_tokens=15,
        latency_ms=12.5,
        cost_usd=0.000002,
        pricing_known=True,
        max_tokens=64,
        temperature=0.7,
        prompt="hello",
        response="hi",
    )
    base.update(overrides)
    return RequestRecord(**base)


def test_migrations_set_schema_version(tmp_path):
    Storage(tmp_path / "m.db")
    conn = sqlite3.connect(tmp_path / "m.db")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == max(MIGRATIONS)
    conn.close()


def test_reopening_does_not_reapply_migrations(tmp_path):
    Storage(tmp_path / "m.db")
    Storage(tmp_path / "m.db")  # must not raise "table already exists"


def test_insert_and_fetch_round_trip(tmp_path):
    storage = Storage(tmp_path / "r.db")
    record = make_record()
    storage.insert(record)

    fetched = storage.get_request(record.request_id)
    assert fetched["prompt"] == "hello"
    assert fetched["pricing_known"] is True
    assert fetched["cost_usd"] == 0.000002

    rows = storage.fetch_since("1970-01-01T00:00:00.000+00:00")
    assert len(rows) == 1


def test_list_requests_is_newest_first_and_paginated(tmp_path):
    storage = Storage(tmp_path / "p.db")
    for _ in range(3):
        storage.insert(make_record())
    page = storage.list_requests(limit=2, offset=0)
    assert len(page) == 2
    assert page[0]["id"] > page[1]["id"]


def test_check_constraint_rejects_bad_status(tmp_path):
    storage = Storage(tmp_path / "c.db")
    try:
        storage.insert(make_record(status="weird"))
    except sqlite3.IntegrityError:
        return
    raise AssertionError("expected IntegrityError")
