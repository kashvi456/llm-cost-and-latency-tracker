"""SQLite storage with versioned, forward-only migrations (tracked via PRAGMA user_version)."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from llm_tracker.models import RequestRecord

MIGRATIONS: dict[int, str] = {
    1: """
    CREATE TABLE IF NOT EXISTS llm_requests (
        id                INTEGER PRIMARY KEY AUTOINCREMENT,
        request_id        TEXT    NOT NULL UNIQUE,
        created_at        TEXT    NOT NULL,
        provider          TEXT    NOT NULL,
        model             TEXT    NOT NULL,
        status            TEXT    NOT NULL CHECK (status IN ('success', 'error')),
        error_type        TEXT,
        attempts          INTEGER NOT NULL DEFAULT 1,
        prompt_tokens     INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        cached_tokens     INTEGER NOT NULL DEFAULT 0,
        total_tokens      INTEGER NOT NULL DEFAULT 0,
        latency_ms        REAL    NOT NULL,
        cost_usd          REAL,
        pricing_known     INTEGER NOT NULL DEFAULT 0,
        max_tokens        INTEGER NOT NULL,
        temperature       REAL    NOT NULL,
        prompt            TEXT,
        response          TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_requests_created_at ON llm_requests (created_at);
    CREATE INDEX IF NOT EXISTS idx_requests_provider_model ON llm_requests (provider, model);
    """,
}

COLUMNS = (
    "request_id",
    "created_at",
    "provider",
    "model",
    "status",
    "error_type",
    "attempts",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "total_tokens",
    "latency_ms",
    "cost_usd",
    "pricing_known",
    "max_tokens",
    "temperature",
    "prompt",
    "response",
)


class Storage:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _migrate(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            current = conn.execute("PRAGMA user_version").fetchone()[0]
            for version in sorted(MIGRATIONS):
                if version > current:
                    conn.executescript(MIGRATIONS[version])
                    conn.execute(f"PRAGMA user_version = {int(version)}")

    def insert(self, record: RequestRecord) -> int:
        placeholders = ", ".join("?" for _ in COLUMNS)
        values = [getattr(record, column) for column in COLUMNS]
        with self._connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO llm_requests ({', '.join(COLUMNS)}) VALUES ({placeholders})",
                values,
            )
            return int(cursor.lastrowid or 0)

    def fetch_since(self, since_iso: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM llm_requests WHERE created_at >= ? ORDER BY created_at ASC",
                (since_iso,),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def list_requests(self, limit: int = 50, offset: int = 0) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM llm_requests ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def get_request(self, request_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM llm_requests WHERE request_id = ?", (request_id,)
            ).fetchone()
        return _row_to_dict(row) if row else None


def _row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["pricing_known"] = bool(data["pricing_known"])
    return data
