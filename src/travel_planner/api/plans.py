import uuid
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from travel_planner.agents.nodes.review import ReviewDecision
from travel_planner.agents.state import Issue, PlanStatus, Step, initial_state
from travel_planner.api.export import render_plan_view
from travel_planner.core.log import logger
from travel_planner.domain.itinerary import Itinerary
from travel_planner.domain.trip import TripRequest


class PlanNotFoundError(LookupError):
    pass


class PlanConflictError(RuntimeError):
    pass


class PlanFailedError(RuntimeError):
    def __init__(self, plan_id: str, message: str) -> None:
        super().__init__(message)
        self.plan_id = plan_id


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[str] = Field(default_factory=list)


class PlanView(BaseModel):
    plan_id: str
    status: PlanStatus
    message: str | None = None
    request: TripRequest | None = None
    itinerary: Itinerary | None = None
    feasibility: str | None = None
    pushback: str | None = None
    issues: list[Issue] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    markdown: str = ""


def summarise_usage(steps: list[Step]) -> Usage:
    calls = [call for step in steps for call in step.llm_calls]
    return Usage(
        llm_calls=len(calls),
        input_tokens=sum(call.input_tokens for call in calls),
        output_tokens=sum(call.output_tokens for call in calls),
        tool_calls=[name for step in steps for name in step.tool_calls],
    )


def view_from_state(plan_id: str, values: dict[str, Any]) -> PlanView:
    steps = values.get("steps", [])
    view = PlanView(
        plan_id=plan_id,
        status=values.get("status", "running"),
        message=values.get("message"),
        request=values.get("request"),
        itinerary=values.get("itinerary"),
        feasibility=values.get("feasibility"),
        pushback=values.get("pushback"),
        issues=values.get("issues", []),
        steps=steps,
        usage=summarise_usage(steps),
    )
    view.markdown = render_plan_view(view)
    return view


class PlanService:
    def __init__(self, graph: CompiledStateGraph) -> None:
        self.graph = graph

    @staticmethod
    def config(plan_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": plan_id}}

    def get(self, plan_id: str) -> PlanView:
        snapshot = self.graph.get_state(self.config(plan_id))
        if not snapshot.values:
            raise PlanNotFoundError(plan_id)
        return view_from_state(plan_id, snapshot.values)

    def _run(self, plan_id: str, payload: Any) -> PlanView:
        config = self.config(plan_id)
        try:
            self.graph.invoke(payload, config)
        except Exception as exc:
            logger.exception("Plan %s failed", plan_id)
            message = f"Planning failed: {type(exc).__name__}"
            self.graph.update_state(config, {"status": "failed", "message": message})
            raise PlanFailedError(plan_id, message) from exc
        return self.get(plan_id)

    def start(self, question: str) -> PlanView:
        plan_id = uuid.uuid4().hex
        return self._run(plan_id, initial_state(question))

    def decide(self, plan_id: str, decision: ReviewDecision) -> PlanView:
        if self.get(plan_id).status != "awaiting_approval":
            raise PlanConflictError(f"plan {plan_id} is not awaiting approval")
        return self._run(plan_id, Command(resume=decision.model_dump()))
