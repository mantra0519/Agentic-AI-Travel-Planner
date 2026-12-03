import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fakes import make_client, make_service, plan
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from travel_planner.observability import tracing, usage
from travel_planner.observability.tracing import TracingClient


@pytest.fixture(scope="module")
def exporter() -> Iterator[InMemorySpanExporter]:
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    trace.set_tracer_provider(provider)
    tracing.tracer = trace.get_tracer("test")
    return memory


def test_plan_run_emits_node_llm_and_tool_spans(exporter: InMemorySpanExporter) -> None:
    exporter.clear()
    client = TracingClient(make_client([plan()]), provider="groq")
    make_service(client).start("Plan 2 days in Lisbon")

    spans = {span.name: span for span in exporter.get_finished_spans()}
    names = list(spans)
    assert "graph.node planner" in names
    assert "execute_tool search_guides" in names
    chat = spans["chat fake-model"]
    assert chat.attributes["gen_ai.operation.name"] == "chat"
    assert chat.attributes["gen_ai.request.model"] == "fake-model"
    assert chat.attributes["gen_ai.usage.input_tokens"] > 0
    planner = spans["graph.node planner"]
    assert planner.attributes["travel.llm_calls"] == 1
    tool = spans["execute_tool search_guides"]
    assert tool.attributes["gen_ai.tool.name"] == "search_guides"


def test_cost_estimate_uses_list_prices() -> None:
    assert tracing.estimated_cost("openai/gpt-oss-120b", 1_000_000, 1_000_000) == pytest.approx(
        1.04
    )
    assert tracing.estimated_cost("unknown", 10, 10) == 0.0


@pytest.fixture
def usage_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "usage.db"
    monkeypatch.setattr(usage, "DB_PATH", str(path))
    usage._init_db()
    return path


def test_stats_aggregate_latency_tokens_cost_and_guard_blocks(usage_db: Path) -> None:
    for latency in (100, 200, 300, 400):
        usage.log_request(
            request_id="r",
            question="q",
            status="success",
            latency_ms=latency,
            input_tokens=1000,
            output_tokens=500,
            cost_usd=0.01,
        )
    usage.log_request(request_id="r", question="q", status="error", latency_ms=50, error="boom")
    usage.log_request(
        request_id="r",
        question="q",
        status="rejected",
        latency_ms=5,
        guard_label="prompt_injection",
    )
    usage.log_request(
        request_id="r", question="q", status="rejected", latency_ms=5, guard_label="off_topic"
    )

    stats = usage.get_stats()

    assert stats["total_requests"] == 7
    assert stats["success_rate"] == 0.8
    assert stats["latency_ms"] == {"p50": 250.0, "p95": 385.0}
    assert stats["guard_blocks_by_class"] == {"prompt_injection": 1, "off_topic": 1}
    assert stats["daily"][0]["input_tokens"] == 4000
    assert stats["daily"][0]["cost_usd"] == 0.04
    assert stats["recent_errors"][0]["error"] == "boom"


def test_old_database_gets_new_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE requests (id INTEGER PRIMARY KEY, "
            "timestamp TEXT DEFAULT (datetime('now')), "
            "request_id TEXT, question TEXT, status TEXT NOT NULL, latency_ms INTEGER, "
            "saved_filename TEXT, error TEXT)"
        )
    monkeypatch.setattr(usage, "DB_PATH", str(path))
    usage._init_db()
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(requests)")}
    assert set(usage.COLUMNS) <= columns
