from collections.abc import Callable
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from travel_planner.agents import prompts
from travel_planner.agents.state import PlanState, Step
from travel_planner.core.llm import ChatClient
from travel_planner.domain.trip import Constraint, TripRequest

NOT_TRAVEL_MESSAGE = "I can only help with planning trips. Tell me where and for how long."


class RequestExtraction(BaseModel):
    is_travel_request: bool
    destination: str | None = None
    origin: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    num_days: int | None = None
    adults: int = 1
    children: int = 0
    budget_amount: float | None = None
    budget_currency: str | None = None
    interests: list[str] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)
    notes: str | None = None
    missing: list[str] = Field(default_factory=list)


def to_trip_request(extraction: RequestExtraction) -> TripRequest:
    budget = None
    if extraction.budget_amount is not None:
        budget = {"amount": extraction.budget_amount, "currency": extraction.budget_currency or ""}
    return TripRequest(
        destination=extraction.destination or "",
        origin=extraction.origin,
        start_date=extraction.start_date,
        end_date=extraction.end_date,
        num_days=extraction.num_days,
        travellers={"adults": max(extraction.adults, 1), "children": extraction.children},
        budget=budget,
        interests=extraction.interests[:10],
        constraints=extraction.constraints,
        notes=extraction.notes,
    )


def describe_validation_error(exc: ValidationError) -> str:
    problems = [error["msg"].removeprefix("Value error, ") for error in exc.errors()]
    return "I need a bit more detail: " + "; ".join(problems) + "."


def make_parse_node(client: ChatClient, today: Callable[[], date]) -> Callable:
    def parse_request(state: PlanState) -> PlanState:
        messages = [
            SystemMessage(prompts.PARSE.format(today=today().isoformat())),
            HumanMessage(state["question"]),
        ]
        extraction, call = client.structured(RequestExtraction, messages, node="parse")
        step = Step(node="parse", llm_calls=[call])
        if not extraction.is_travel_request:
            return {"status": "needs_clarification", "message": NOT_TRAVEL_MESSAGE, "steps": [step]}
        try:
            request = to_trip_request(extraction)
        except ValidationError as exc:
            message = describe_validation_error(exc)
            return {"status": "needs_clarification", "message": message, "steps": [step]}
        return {"request": request, "steps": [step]}

    return parse_request
