from collections.abc import Callable
from typing import Literal

from langgraph.types import interrupt
from pydantic import BaseModel, Field

from travel_planner.agents.state import PlanState, Step


class ReviewDecision(BaseModel):
    action: Literal["approve", "edit"]
    instructions: str = Field(default="", max_length=500)


def review_payload(state: PlanState) -> dict:
    itinerary = state.get("itinerary")
    return {
        "feasibility": state.get("feasibility"),
        "pushback": state.get("pushback"),
        "issues": [issue.model_dump() for issue in state.get("issues", [])],
        "itinerary": itinerary.model_dump(mode="json") if itinerary else None,
    }


def make_review(max_edit_rounds: int) -> Callable:
    def human_review(state: PlanState) -> PlanState:
        decision = ReviewDecision.model_validate(interrupt(review_payload(state)))
        if decision.action == "edit" and state["edit_round"] < max_edit_rounds:
            return {
                "status": "running",
                "instructions": [f"Traveller's change request: {decision.instructions}"],
                "edit_round": state["edit_round"] + 1,
                "repair_round": 0,
                "steps": [Step(node="human_review", note="edit requested")],
            }
        note = "approved" if decision.action == "approve" else "edit limit reached; approved"
        return {"status": "approved", "steps": [Step(node="human_review", note=note)]}

    return human_review


def mark_awaiting(state: PlanState) -> PlanState:
    return {"status": "awaiting_approval"}
