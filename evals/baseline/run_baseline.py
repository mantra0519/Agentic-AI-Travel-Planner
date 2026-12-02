import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent.agentic_workflow import GraphBuilder  # noqa: E402
from main import _strip_leaked_tool_call_syntax  # noqa: E402
from utils.settings import get_settings  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
PAUSE_BETWEEN_RUNS_SECONDS = 70
GROQ_USD_PER_M_INPUT = 0.33
GROQ_USD_PER_M_OUTPUT = 0.71

REQUESTS: dict[str, str] = {
    "lisbon_3d_eur": (
        "Plan a 3-day trip to Lisbon for 2 adults with a total budget of 1200 EUR. "
        "We like food and history."
    ),
    "kyoto_5d_vegetarian_jpy": (
        "Plan a 5-day solo trip to Kyoto with a budget of 150000 JPY. I only eat vegetarian food."
    ),
    "montreal_2d_wheelchair_noflight": (
        "Plan a 2-day weekend in Montreal from Toronto for a wheelchair user. "
        "Budget 600 CAD, no flights."
    ),
    "reykjavik_4d_family_usd": (
        "Plan a 4-day trip to Reykjavik for 2 adults and 2 children with 2000 USD in total. "
        "We are interested in nature."
    ),
    "paris_7d_impossible_budget": (
        "Plan a 7-day trip to Paris for 2 people from New York with a total budget of 100 USD "
        "including flights."
    ),
}


@dataclass
class RunRecord:
    request_id: str
    question: str
    status: str
    latency_s: float
    attempt: int = 1
    finish_reason: str | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    est_cost_usd: float = 0.0
    tool_calls: list[str] = field(default_factory=list)
    tool_errors: int = 0
    leaked_tool_syntax: bool = False
    output_chars: int = 0
    error: str | None = None


def git_sha() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    )
    return result.stdout.strip()


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return round(
        input_tokens * GROQ_USD_PER_M_INPUT / 1e6 + output_tokens * GROQ_USD_PER_M_OUTPUT / 1e6, 5
    )


def redact(text: str) -> str:
    return re.sub(r"org_[a-z0-9]+", "org_<redacted>", text)


def summarise_messages(record: RunRecord, messages: list[BaseMessage]) -> None:
    for message in messages:
        if isinstance(message, AIMessage):
            record.llm_calls += 1
            usage = message.usage_metadata or {}
            record.input_tokens += usage.get("input_tokens", 0)
            record.output_tokens += usage.get("output_tokens", 0)
            record.tool_calls.extend(call["name"] for call in message.tool_calls)
        elif isinstance(message, ToolMessage) and message.status == "error":
            record.tool_errors += 1
    record.est_cost_usd = estimate_cost(record.input_tokens, record.output_tokens)


def run_one(app, request_id: str, question: str, attempt: int) -> tuple[RunRecord, str]:
    start = time.perf_counter()
    try:
        output = app.invoke({"messages": [question]})
    except Exception as exc:  # noqa: BLE001
        latency = round(time.perf_counter() - start, 2)
        error = redact(repr(exc))[:500]
        return RunRecord(request_id, question, "error", latency, attempt, error=error), ""
    latency = round(time.perf_counter() - start, 2)
    record = RunRecord(request_id, question, "success", latency, attempt)
    summarise_messages(record, output["messages"])
    final = output["messages"][-1]
    record.finish_reason = final.response_metadata.get("finish_reason")
    raw = final.content or ""
    record.leaked_tool_syntax = "<function=" in raw
    answer = _strip_leaked_tool_call_syntax(raw)
    record.output_chars = len(answer)
    if not answer.strip():
        record.status = "empty"
    return record, answer


def load_previous_runs() -> list[dict]:
    path = OUT_DIR / "results.json"
    if not path.exists():
        return []
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    for run in runs:
        run.setdefault("attempt", 1)
        run.setdefault("finish_reason", None)
        run["error"] = redact(run["error"]) if run["error"] else None
        run["est_cost_usd"] = estimate_cost(run["input_tokens"], run["output_tokens"])
    return runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(REQUESTS), default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    app = GraphBuilder(model_provider=settings.model_provider)()
    runs = load_previous_runs() if args.only else []
    selected = args.only or list(REQUESTS)
    for index, request_id in enumerate(selected):
        if index:
            time.sleep(PAUSE_BETWEEN_RUNS_SECONDS)
        attempt = 1 + sum(run["request_id"] == request_id for run in runs)
        record, answer = run_one(app, request_id, REQUESTS[request_id], attempt)
        runs.append(asdict(record))
        if answer:
            (OUT_DIR / f"{request_id}.md").write_text(answer, encoding="utf-8")
        print(f"{request_id}: {record.status} {record.latency_s}s finish={record.finish_reason}")
    summary = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "provider": settings.model_provider,
        "llm_max_tokens": settings.llm_max_tokens,
        "pricing_usd_per_m_tokens": {
            "input": GROQ_USD_PER_M_INPUT,
            "output": GROQ_USD_PER_M_OUTPUT,
            "source": "console.groq.com/docs/model/openai/gpt-oss-120b, read 2026-12-02",
        },
        "runs": runs,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
