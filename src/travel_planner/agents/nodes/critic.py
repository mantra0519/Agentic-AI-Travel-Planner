from collections.abc import Callable

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from travel_planner.agents import prompts
from travel_planner.agents.checks import deterministic_issues
from travel_planner.agents.state import Issue, PlanState, Step
from travel_planner.core.llm import ChatClient, LLMCall
from travel_planner.core.settings import Settings
from travel_planner.domain.itinerary import Itinerary


class SoftIssue(BaseModel):
    message: str
    blocking: bool = False


class CriticReview(BaseModel):
    issues: list[SoftIssue] = Field(default_factory=list)


def summarise_for_review(itinerary: Itinerary) -> str:
    lines = [f"Request: {itinerary.request.model_dump_json(exclude_none=True)}"]
    for day in itinerary.days:
        for item in day.items:
            lines.append(
                f"Day {day.day_number} {item.start_time:%H:%M} {item.category}: {item.place}"
            )
    return "\n".join(lines)


def soft_review(client: ChatClient, itinerary: Itinerary) -> tuple[list[Issue], LLMCall]:
    messages = [SystemMessage(prompts.CRITIC), HumanMessage(summarise_for_review(itinerary))]
    review, call = client.structured(CriticReview, messages, node="critic")
    issues = [
        Issue(
            code="soft_blocking" if soft.blocking else "soft", message=soft.message, severity="soft"
        )
        for soft in review.issues
    ]
    return issues, call


def needs_repair(issues: list[Issue]) -> bool:
    return any(issue.severity == "hard" or issue.code == "soft_blocking" for issue in issues)


def find_issues(
    state: PlanState, client: ChatClient, settings: Settings
) -> tuple[list[Issue], list[LLMCall]]:
    itinerary = state.get("itinerary")
    issues = list(state.get("issues", []))
    if itinerary is None:
        if not issues:
            issues.append(
                Issue(code="no_plan", message="The planner returned no usable itinerary.")
            )
        return issues, []
    evidence = {item.id: item.text for item in state["evidence"]}
    issues += deterministic_issues(itinerary, evidence, settings.budget_tolerance)
    if issues or not settings.critic_llm_enabled:
        return issues, []
    soft, call = soft_review(client, itinerary)
    return issues + soft, [call]


def make_critic(client: ChatClient, settings: Settings) -> Callable:
    def critic(state: PlanState) -> PlanState:
        if state.get("feasibility") == "infeasible":
            return {"issues": [], "steps": [Step(node="critic", note="planner judged infeasible")]}
        issues, calls = find_issues(state, client, settings)
        repair = needs_repair(issues) and state["repair_round"] < settings.max_repair_rounds
        update: PlanState = {"issues": issues, "steps": [Step(node="critic", llm_calls=calls)]}
        if repair:
            update["instructions"] = [issue.message for issue in issues]
            update["repair_round"] = state["repair_round"] + 1
        return update

    return critic
