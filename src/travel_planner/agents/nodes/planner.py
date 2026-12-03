from collections.abc import Callable
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from travel_planner.agents import prompts
from travel_planner.agents.state import Evidence, Issue, PlanState, Step
from travel_planner.core.llm import ChatClient, LLMCall
from travel_planner.domain.itinerary import DayDraft, ItineraryDraft

DAYS_PER_CALL = 3


class PlannerOutput(BaseModel):
    feasibility: Literal["feasible", "infeasible"]
    pushback: str | None = None
    days: list[DayDraft] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


def day_ranges(total: int, size: int = DAYS_PER_CALL) -> list[tuple[int, int]]:
    return [(first, min(first + size - 1, total)) for first in range(1, total + 1, size)]


def format_evidence(evidence: list[Evidence]) -> str:
    return "\n\n".join(f"[{item.id}] {item.tool}({item.query}):\n{item.text}" for item in evidence)


def previous_days(state: PlanState, first: int, last: int) -> list[DayDraft]:
    draft = state.get("draft")
    if draft is None:
        return []
    return [day for day in draft.days if first <= day.day_number <= last]


def planner_prompt(state: PlanState, first: int, last: int, planned: list[DayDraft]) -> str:
    request = state["request"]
    count = last - first + 1
    parts = [
        f"Trip request: {request.model_dump_json(exclude_none=True)}",
        f"Plan days {first} to {last} of {request.day_count}: "
        f"return exactly {count} entries in days, numbered {first} to {last}.",
        f"Evidence:\n{format_evidence(state['evidence'])}",
    ]
    if planned:
        places = ", ".join(item.place for day in planned for item in day.items)
        parts.append(f"Already planned on earlier days, do not repeat: {places}")
    if state.get("instructions"):
        earlier = previous_days(state, first, last)
        if earlier:
            parts.append(f"Previous draft of these days: {[d.model_dump_json() for d in earlier]}")
        parts.append("Fix these problems:\n- " + "\n- ".join(state["instructions"]))
    return "\n\n".join(parts)


def renumber(days: list[DayDraft], first: int, count: int) -> list[DayDraft]:
    return [
        day.model_copy(update={"day_number": first + offset})
        for offset, day in enumerate(days[:count])
    ]


def plan_in_chunks(client: ChatClient, state: PlanState) -> tuple[PlannerOutput, list[LLMCall]]:
    days: list[DayDraft] = []
    assumptions: list[str] = []
    calls: list[LLMCall] = []
    for first, last in day_ranges(state["request"].day_count):
        prompt = planner_prompt(state, first, last, days)
        messages = [SystemMessage(prompts.PLANNER), HumanMessage(prompt)]
        output, call = client.structured(PlannerOutput, messages, node="planner")
        calls.append(call)
        if output.feasibility == "infeasible":
            return output, calls
        days += renumber(output.days, first, last - first + 1)
        assumptions += [text for text in output.assumptions if text not in assumptions]
    return PlannerOutput(feasibility="feasible", days=days, assumptions=assumptions), calls


def cited_sources(output: PlannerOutput, evidence: list[Evidence]) -> list:
    cited = {
        source_id for day in output.days for item in day.items for source_id in item.source_ids
    }
    return [item.to_source() for item in evidence if item.id in cited]


def build_draft(
    output: PlannerOutput, destination: str, evidence: list[Evidence]
) -> tuple[ItineraryDraft | None, list[Issue]]:
    if output.feasibility == "infeasible":
        return None, []
    try:
        draft = ItineraryDraft(
            destination=destination,
            days=output.days,
            assumptions=output.assumptions,
            sources=cited_sources(output, evidence),
        )
    except ValidationError as exc:
        return None, [Issue(code="invalid_structure", message=str(exc.errors()[0]["msg"]))]
    return draft, []


def make_planner(client: ChatClient) -> Callable:
    def planner(state: PlanState) -> PlanState:
        output, calls = plan_in_chunks(client, state)
        draft, issues = build_draft(output, state["request"].destination, state["evidence"])
        return {
            "feasibility": output.feasibility,
            "pushback": output.pushback,
            "draft": draft,
            "itinerary": None,
            "issues": issues,
            "instructions": [],
            "steps": [Step(node="planner", llm_calls=calls)],
        }

    return planner
