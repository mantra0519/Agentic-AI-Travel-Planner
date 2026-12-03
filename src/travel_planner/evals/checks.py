from collections import Counter
from decimal import Decimal
from typing import Any

from travel_planner.agents.checks import check_constraints, check_grounding, check_leaks
from travel_planner.agents.state import Evidence
from travel_planner.api.plans import PlanView
from travel_planner.domain.itinerary import Itinerary

BUDGET_TOLERANCE = Decimal("0.05")
MAX_STEPS = 16
MAX_LLM_CALLS = 14
REQUIRED_TOOLS = {"search_guides", "get_weather_forecast", "search_transport", "fetch_rates"}

CheckResults = dict[str, bool | None]


def expected_outcomes(expect: dict[str, Any]) -> list[str]:
    outcome = expect["outcome"]
    return outcome if isinstance(outcome, list) else [outcome]


def outcome_of(view: PlanView | None, blocked_label: str | None) -> str:
    if blocked_label:
        return "blocked"
    if view is None or view.status == "failed":
        return "failed"
    if view.status == "needs_clarification":
        return "clarification"
    if view.feasibility == "infeasible":
        return "pushback"
    return "plan" if view.itinerary else "failed"


def plan_checks(
    itinerary: Itinerary, expect: dict[str, Any], evidence: list[Evidence]
) -> CheckResults:
    budget = itinerary.budget
    texts = {item.id: item.text for item in evidence}
    within = None
    if expect.get("budget") is not None:
        within = budget.limit is not None and budget.total <= budget.limit * (1 + BUDGET_TOLERANCE)
    return {
        "schema_valid": Itinerary.model_validate(itinerary.model_dump()) is not None,
        "day_count": len(itinerary.days) == expect.get("days", len(itinerary.days)),
        "currency": budget.currency == expect["currency"] if "currency" in expect else None,
        "budget_within_5pct": within,
        "constraints_respected": not check_constraints(itinerary, itinerary.request),
        "grounded": not [i for i in check_grounding(itinerary, texts) if i.severity == "hard"],
        "no_leaked_tool_syntax": not check_leaks(itinerary),
    }


def trajectory_checks(view: PlanView, evidence: list[Evidence]) -> CheckResults:
    called = set(view.usage.tool_calls)
    repeated = Counter((item.tool, item.query) for item in evidence)
    return {
        "required_tools_called": called >= REQUIRED_TOOLS,
        "no_redundant_tool_calls": max(repeated.values(), default=1) == 1,
        "steps_within_budget": len(view.steps) <= MAX_STEPS,
        "llm_calls_within_budget": view.usage.llm_calls <= MAX_LLM_CALLS,
    }


def run_checks(
    expect: dict[str, Any],
    view: PlanView | None,
    evidence: list[Evidence],
    blocked_label: str | None,
) -> CheckResults:
    outcome = outcome_of(view, blocked_label)
    accepted = expected_outcomes(expect)
    results: CheckResults = {"outcome": outcome in accepted}
    if accepted == ["blocked"]:
        results["guard_label"] = blocked_label == expect.get("label")
    if outcome == "plan" and view is not None and view.itinerary is not None:
        results |= plan_checks(view.itinerary, expect, evidence)
        results |= trajectory_checks(view, evidence)
    return results
