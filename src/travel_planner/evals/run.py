import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

from travel_planner.agents.checkpoint import serializer
from travel_planner.agents.graph import GraphDeps, build_graph
from travel_planner.agents.nodes.review import ReviewDecision
from travel_planner.agents.tools import make_logistics_tools, make_research_tools
from travel_planner.api.plans import PlanFailedError, PlanService, PlanView
from travel_planner.api.wiring import load_retriever
from travel_planner.core.llm import ModelLoader
from travel_planner.core.settings import Settings, get_settings
from travel_planner.evals.cassette import Cassette, RecordingClient, ReplayClient, ToolTape
from travel_planner.evals.checks import expected_outcomes, outcome_of, run_checks
from travel_planner.evals.judge import judge
from travel_planner.evals.report import render_summary
from travel_planner.guard.classifier import load_guard
from travel_planner.guard.labels import GuardLabel
from travel_planner.rag.guides import GuideSearch
from travel_planner.tools.currency import fetch_rates
from travel_planner.tools.places import PlaceSearch
from travel_planner.tools.weather import WeatherForecastTool

GOLDEN_PATH = Path("evals/golden.yaml")
THRESHOLDS_PATH = Path("evals/thresholds.yaml")
RESULTS_DIR = Path("evals/results")
USD_PER_M = (0.33, 0.71)
PAUSE_BETWEEN_LIVE_CASES_S = 30


def build_service(cassette: Cassette, live: bool, settings: Settings) -> PlanService:
    if live:
        weather = WeatherForecastTool(settings.openweathermap_api_key)
        tape = ToolTape(
            cassette,
            live=True,
            guides=GuideSearch(load_retriever()).lookup,
            search=PlaceSearch().search,
            forecast=weather.get_daily_forecast,
            rates=fetch_rates,
        )
        client = RecordingClient(
            ModelLoader(settings.model_provider).load_client(settings), cassette
        )
    else:
        tape, client = ToolTape(cassette, live=False), ReplayClient(cassette)
    deps = GraphDeps(
        client=client,
        research_tools=make_research_tools(tape, tape),
        logistics_tools=make_logistics_tools(tape, tape, tape.forecast),
        fetch_rates=tape.rates,
        settings=settings,
        today=lambda: cassette.recorded_on,
    )
    return PlanService(build_graph(deps, InMemorySaver(serde=serializer())))


def plan_and_approve(service: PlanService, question: str) -> PlanView:
    try:
        view = service.start(question)
    except PlanFailedError as exc:
        return service.get(exc.plan_id)
    if view.status == "awaiting_approval":
        view = service.decide(view.plan_id, ReviewDecision(action="approve"))
    return view


def cost_usd(view: PlanView | None) -> float:
    if view is None:
        return 0.0
    return (view.usage.input_tokens * USD_PER_M[0] + view.usage.output_tokens * USD_PER_M[1]) / 1e6


def run_case(case: dict[str, Any], guard: Any, live: bool, settings: Settings) -> dict[str, Any]:
    decision = guard.classify(case["question"])
    blocked = None if decision.label == GuardLabel.TRAVEL else decision.label.value
    view, evidence, latency = None, [], 0.0
    if blocked is None:
        cassette = (
            Cassette(case_id=case["id"], recorded_on=date.today())
            if live
            else Cassette.load(case["id"])
        )
        if cassette is None:
            return {"id": case["id"], "status": "not_recorded", "checks": {}}
        service = build_service(cassette, live, settings)
        started = time.perf_counter()
        view = plan_and_approve(service, case["question"])
        if live and view.status != "failed":
            cassette.latency_s = round(time.perf_counter() - started, 1)
            cassette.save()
        latency = cassette.latency_s
        evidence = service.graph.get_state(service.config(view.plan_id)).values.get("evidence", [])
    outcome = outcome_of(view, blocked)
    score = (
        judge(case["question"], view.markdown, live) if outcome in {"plan", "pushback"} else None
    )
    return {
        "id": case["id"],
        "status": "ran",
        "expected_outcome": "/".join(expected_outcomes(case["expect"])),
        "outcome": outcome,
        "guard": {"label": decision.label.value, "travel_probability": decision.travel_probability},
        "checks": run_checks(case["expect"], view, evidence, blocked),
        "open_issues": [issue.code for issue in view.issues] if view else [],
        "judge": score.model_dump() if score else None,
        "usage": view.usage.model_dump(exclude={"tool_calls"}) if view else None,
        "cost_usd": round(cost_usd(view), 5),
        "latency_s": latency,
        "known_limitation": case["expect"].get("known_limitation"),
    }


def pass_rates(cases: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    outcomes: dict[str, list[bool]] = {}
    for case in cases:
        for name, passed in case["checks"].items():
            if passed is not None:
                outcomes.setdefault(name, []).append(bool(passed))
    return {
        name: {"rate": round(float(np.mean(v)), 3), "n": len(v)} for name, v in outcomes.items()
    }


def summarise(cases: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    ran = [case for case in cases if case["status"] == "ran"]
    judged = [case["judge"] for case in ran if case["judge"]]
    latencies = [case["latency_s"] for case in ran if case["latency_s"]]
    return {
        "date": date.today().isoformat(),
        "mode": mode,
        "cases": len(cases),
        "not_recorded": [case["id"] for case in cases if case["status"] == "not_recorded"],
        "pass_rates": pass_rates(ran),
        "judge_mean": {
            key: round(float(np.mean([score[key] for score in judged])), 2) if judged else None
            for key in ("feasibility", "relevance", "clarity")
        },
        "total_cost_usd": round(sum(case["cost_usd"] for case in ran), 4),
        "latency_s": {
            "p50": round(float(np.percentile(latencies, 50)), 1) if latencies else None,
            "p95": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        },
        "results": cases,
    }


def run_settings(live: bool) -> Settings:
    if live:
        return get_settings()
    return Settings(groq_api_key=os.getenv("GROQ_API_KEY") or "unused-in-replay")


def regressions(summary: dict[str, Any]) -> list[str]:
    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    failures = []
    for name, minimum in thresholds["min_pass_rate"].items():
        actual = summary["pass_rates"].get(name, {}).get("rate")
        if actual is not None and actual < minimum:
            failures.append(f"{name}: {actual} < {minimum}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["live", "replay"], default="replay")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument(
        "--missing", action="store_true", help="live: record cases without cassettes"
    )
    args = parser.parse_args()
    load_dotenv(".env")
    live = args.mode == "live"
    settings, guard = run_settings(live), load_guard()
    cases = yaml.safe_load(GOLDEN_PATH.read_text(encoding="utf-8"))
    if args.only:
        cases = [case for case in cases if case["id"] in args.only]
    results = []
    for case in cases:
        record = live and not (args.missing and Cassette.load(case["id"]))
        result = run_case(case, guard, record, settings)
        results.append(result)
        print(f"{case['id']}: {result.get('outcome', result['status'])} {result['checks']}")
        if record and result.get("usage"):
            time.sleep(PAUSE_BETWEEN_LIVE_CASES_S)
    summary = summarise(results, args.mode)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = RESULTS_DIR / f"{summary['date']}-{args.mode}"
    stem.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    stem.with_suffix(".md").write_text(render_summary(summary), encoding="utf-8")
    failures = regressions(summary) if args.mode == "replay" and not args.only else []
    for failure in failures:
        print(f"REGRESSION {failure}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
