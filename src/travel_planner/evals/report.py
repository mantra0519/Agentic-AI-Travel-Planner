import json
from pathlib import Path
from typing import Any

BASELINE_PATH = Path("evals/baseline/results.json")
BASELINE_OUTCOME = {
    "lisbon_3d_eur": "cut off on day 2",
    "kyoto_5d_vegetarian_jpy": "429 rate limit, no output (2 attempts)",
    "montreal_2d_wheelchair_noflight": "cut off on day 2",
    "reykjavik_4d_family_usd": "cut off before the itinerary",
    "paris_7d_impossible_budget": "declined",
}


def baseline_rows() -> dict[str, dict[str, Any]]:
    if not BASELINE_PATH.exists():
        return {}
    runs = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["runs"]
    latest = {run["request_id"]: run for run in runs}
    return latest


def check_table(summary: dict[str, Any]) -> list[str]:
    lines = ["| Check | Pass rate | n |", "|---|---|---|"]
    for name, value in sorted(summary["pass_rates"].items()):
        lines.append(f"| {name} | {value['rate']:.0%} | {value['n']} |")
    return lines


def case_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        "| Case | Expected | Outcome | Failed checks | Open issues | Judge F/R/C "
        "| Tokens in/out | s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for case in summary["results"]:
        if case["status"] != "ran":
            lines.append(f"| {case['id']} | - | not recorded | - | - | - | - | - |")
            continue
        failed = [name for name, passed in case["checks"].items() if passed is False]
        score = case["judge"]
        judged = f"{score['feasibility']}/{score['relevance']}/{score['clarity']}" if score else "-"
        usage = case["usage"]
        tokens = f"{usage['input_tokens']}/{usage['output_tokens']}" if usage else "0/0"
        lines.append(
            f"| {case['id']} | {case['expected_outcome']} | {case['outcome']} | "
            f"{', '.join(failed) or '-'} | {', '.join(case['open_issues']) or '-'} | {judged} | "
            f"{tokens} | {case['latency_s'] or '-'} |"
        )
    return lines


def baseline_table(summary: dict[str, Any]) -> list[str]:
    baseline = baseline_rows()
    current = {case["id"]: case for case in summary["results"]}
    lines = [
        "| Request | Baseline outcome | Baseline tokens in/out | Now | Now tokens in/out |",
        "|---|---|---|---|---|",
    ]
    for case_id, outcome in BASELINE_OUTCOME.items():
        before = baseline.get(case_id, {})
        now = current.get(case_id, {})
        usage = now.get("usage") or {}
        failed = [name for name, passed in now.get("checks", {}).items() if passed is False]
        now_text = f"{now.get('outcome', '-')}" + (
            f" (failed: {', '.join(failed)})" if failed else ""
        )
        lines.append(
            f"| {case_id} | {outcome} | {before.get('input_tokens', '-')}/"
            f"{before.get('output_tokens', '-')} | {now_text} | "
            f"{usage.get('input_tokens', '-')}/{usage.get('output_tokens', '-')} |"
        )
    return lines


def render_summary(summary: dict[str, Any]) -> str:
    judge = summary["judge_mean"]
    lines = [
        f"# Evaluation, {summary['date']} ({summary['mode']})",
        "",
        f"{summary['cases']} golden cases. Cost is an estimate at Groq list price for "
        "gpt-oss-120b; runs on the free tier are billed $0. Latency is the live recording time.",
        "",
        f"- Judge means (1-5, gpt-oss-20b): feasibility {judge['feasibility']}, relevance "
        f"{judge['relevance']}, clarity {judge['clarity']}",
        f"- Estimated cost of the run: {summary['total_cost_usd']} USD",
        f"- Plan latency p50 {summary['latency_s']['p50']} s, p95 {summary['latency_s']['p95']} s",
        f"- Cases without cassettes: {summary['not_recorded'] or 'none'}",
        "",
        "## Checks",
        "",
        *check_table(summary),
        "",
        "## Against the step-0 baseline",
        "",
        *baseline_table(summary),
        "",
        "## Cases",
        "",
        *case_table(summary),
    ]
    limitations = [c for c in summary["results"] if c.get("known_limitation")]
    if limitations:
        lines += ["", "## Known limitations", ""]
        lines += [f"- {case['id']}: {case['known_limitation']}" for case in limitations]
    return "\n".join(lines) + "\n"
