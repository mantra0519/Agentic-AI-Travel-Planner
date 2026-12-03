import uuid
from collections.abc import Iterator
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from travel_planner.agents.nodes.review import ReviewDecision
from travel_planner.agents.state import Issue, PlanStatus, Step, initial_state
from travel_planner.api.export import render_plan_view
from travel_planner.core.llm import QuotaExhaustedError
from travel_planner.core.log import logger
from travel_planner.domain.itinerary import Itinerary
from travel_planner.domain.trip import TripRequest

QUOTA_MESSAGE = (
    "The free model quota for this demo is used up for now. It refills over the next few hours. "
    "Meanwhile you can open one of the example trips."
)


def failure_message(exc: BaseException) -> str:
    chain = [exc, exc.__cause__, exc.__context__]
    if any(isinstance(error, QuotaExhaustedError) for error in chain):
        return QUOTA_MESSAGE
    return f"Planning failed: {type(exc).__name__}"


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
            message = failure_message(exc)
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


def progress_event(node: str, update: dict[str, Any] | None) -> dict[str, Any]:
    update = update or {}
    steps = update.get("steps", [])
    event: dict[str, Any] = {
        "type": "progress",
        "node": node,
        "tool_calls": [name for step in steps for name in step.tool_calls],
        "llm_calls": sum(len(step.llm_calls) for step in steps),
        "notes": [step.note for step in steps if step.note],
    }
    if node == "critic":
        event["issues"] = [issue.message for issue in update.get("issues", [])]
        event["repairing"] = bool(update.get("instructions"))
    if node == "planner":
        event["feasibility"] = update.get("feasibility")
    if update.get("message"):
        event["message"] = update["message"]
    return event


def stream_plan(service: PlanService, plan_id: str, payload: Any) -> Iterator[dict[str, Any]]:
    config = service.config(plan_id)
    try:
        for chunk in service.graph.stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if not node.startswith("__"):
                    yield progress_event(node, update)
    except Exception as exc:
        logger.exception("Plan %s failed while streaming", plan_id)
        message = failure_message(exc)
        service.graph.update_state(config, {"status": "failed", "message": message})
    yield {"type": "plan", "plan": service.get(plan_id).model_dump(mode="json")}


def stream_start(service: PlanService, question: str) -> Iterator[dict[str, Any]]:
    plan_id = uuid.uuid4().hex
    yield {"type": "started", "plan_id": plan_id}
    yield from stream_plan(service, plan_id, initial_state(question))


def stream_decision(
    service: PlanService, plan_id: str, decision: ReviewDecision
) -> Iterator[dict[str, Any]]:
    if service.get(plan_id).status != "awaiting_approval":
        raise PlanConflictError(f"plan {plan_id} is not awaiting approval")
    yield from stream_plan(service, plan_id, Command(resume=decision.model_dump()))
