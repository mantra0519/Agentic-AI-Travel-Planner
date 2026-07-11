import os
import sqlite3
import threading
from typing import Optional

DB_PATH = os.getenv("USAGE_DB_PATH", "data/usage.db")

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


_init_db()


def log_request(
    *,
    request_id: str,
    question: str,
    status: str,
    latency_ms: int,
    saved_filename: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    """Best-effort usage log; never raises into the request path."""
    truncated_question = (question or "")[:200]
    params = (request_id, truncated_question, status, latency_ms, saved_filename, error)
    insert_sql = """
        INSERT INTO requests (request_id, question, status, latency_ms, saved_filename, error)
        VALUES (?, ?, ?, ?, ?, ?)
    """
    try:
        with _lock, sqlite3.connect(DB_PATH) as conn:
            try:
                conn.execute(insert_sql, params)
            except sqlite3.OperationalError:
                # DB file/table went missing underneath us (e.g. volume reset) - recreate and retry once.
                _init_db()
                conn.execute(insert_sql, params)
    except sqlite3.Error:
        from logger.logging import logger

        logger.warning("Failed to write usage log entry (request_id=%s)", request_id, exc_info=True)


def count_llm_requests_today() -> int:
    """Count today's requests that actually reached the LLM (success or error,
    but not requests rejected before invocation) - used for the daily cap."""
    _init_db()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM requests "
            "WHERE date(timestamp) = date('now') AND status IN ('success', 'error')"
        ).fetchone()
    return row[0]


def get_stats() -> dict:
    _init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        total = conn.execute("SELECT COUNT(*) AS c FROM requests").fetchone()["c"]
        success = conn.execute(
            "SELECT COUNT(*) AS c FROM requests WHERE status = 'success'"
        ).fetchone()["c"]
        avg_latency = conn.execute(
            "SELECT AVG(latency_ms) AS a FROM requests WHERE status = 'success'"
        ).fetchone()["a"]
        today = conn.execute(
            "SELECT COUNT(*) AS c FROM requests WHERE date(timestamp) = date('now')"
        ).fetchone()["c"]
        recent_errors = conn.execute(
            "SELECT timestamp, request_id, error FROM requests WHERE error IS NOT NULL ORDER BY id DESC LIMIT 5"
        ).fetchall()

    return {
        "total_requests": total,
        "successful_requests": success,
        "success_rate": round(success / total, 4) if total else None,
        "avg_latency_ms": round(avg_latency, 1) if avg_latency else None,
        "requests_today": today,
        "recent_errors": [dict(row) for row in recent_errors],
    }
