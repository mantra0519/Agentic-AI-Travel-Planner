import os
import sqlite3
import threading
from typing import Any

import numpy as np

DB_PATH = os.getenv("USAGE_DB_PATH", "data/usage.db")
COLUMNS = {
    "plan_id": "TEXT",
    "input_tokens": "INTEGER DEFAULT 0",
    "output_tokens": "INTEGER DEFAULT 0",
    "cost_usd": "REAL DEFAULT 0",
    "guard_label": "TEXT",
}
_lock = threading.Lock()


def _init_db() -> None:
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                request_id TEXT,
                question TEXT,
                status TEXT NOT NULL,
                latency_ms INTEGER,
                saved_filename TEXT,
                error TEXT
            )
            """
        )
        existing = {row[1] for row in conn.execute("PRAGMA table_info(requests)")}
        for name, kind in COLUMNS.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE requests ADD COLUMN {name} {kind}")


_init_db()


def log_request(
    *,
    request_id: str,
    question: str,
    status: str,
    latency_ms: int,
    saved_filename: str | None = None,
    error: str | None = None,
    plan_id: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
    guard_label: str | None = None,
) -> None:
    row = {
        "request_id": request_id,
        "question": (question or "")[:200],
        "status": status,
        "latency_ms": latency_ms,
        "saved_filename": saved_filename,
        "error": error,
        "plan_id": plan_id,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "guard_label": guard_label,
    }
    sql = f"INSERT INTO requests ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})"
    try:
        with _lock, sqlite3.connect(DB_PATH) as conn:
            try:
                conn.execute(sql, tuple(row.values()))
            except sqlite3.OperationalError:
                _init_db()
                conn.execute(sql, tuple(row.values()))
    except sqlite3.Error:
        from travel_planner.core.log import logger

        logger.warning("Failed to write usage log entry (request_id=%s)", request_id, exc_info=True)


def count_llm_requests_today() -> int:
    _init_db()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM requests "
            "WHERE date(timestamp) = date('now') AND status IN ('success', 'error')"
        ).fetchone()
    return row[0]


def percentile(values: list[int], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 1) if values else None


def daily_totals(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT date(timestamp) AS day, COUNT(*) AS requests,
               SUM(status = 'success') AS successes, SUM(input_tokens) AS input_tokens,
               SUM(output_tokens) AS output_tokens, ROUND(SUM(cost_usd), 4) AS cost_usd
        FROM requests GROUP BY day ORDER BY day DESC LIMIT 14
        """
    ).fetchall()
    return [dict(row) for row in rows]


def get_stats() -> dict[str, Any]:
    _init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        statuses = dict(
            conn.execute("SELECT status, COUNT(*) FROM requests GROUP BY status").fetchall()
        )
        latencies = [
            r[0] for r in conn.execute("SELECT latency_ms FROM requests WHERE status = 'success'")
        ]
        blocks = dict(
            conn.execute(
                "SELECT guard_label, COUNT(*) FROM requests "
                "WHERE status = 'rejected' AND guard_label IS NOT NULL GROUP BY guard_label"
            ).fetchall()
        )
        recent_errors = conn.execute(
            "SELECT timestamp, request_id, error FROM requests "
            "WHERE status = 'error' ORDER BY id DESC LIMIT 5"
        ).fetchall()
        days = daily_totals(conn)
    total = sum(statuses.values())
    attempted = statuses.get("success", 0) + statuses.get("error", 0)
    return {
        "total_requests": total,
        "by_status": statuses,
        "success_rate": round(statuses.get("success", 0) / attempted, 4) if attempted else None,
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "guard_blocks_by_class": blocks,
        "daily": days,
        "recent_errors": [dict(row) for row in recent_errors],
    }
