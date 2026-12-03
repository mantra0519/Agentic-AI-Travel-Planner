from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from travel_planner.agents import prompts
from travel_planner.agents.state import Evidence, PlanState, Step
from travel_planner.core.llm import ChatClient
from travel_planner.core.log import logger
from travel_planner.domain.trip import Constraint, TripRequest
from travel_planner.observability.tracing import span

ToolCall = dict[str, Any]


@dataclass(frozen=True)
class SpecialistSpec:
    agent: str
    prompt: str
    done_flag: str
    max_calls: int
    required_calls: Callable[[TripRequest], list[ToolCall]]


def describe_trip(request: TripRequest) -> str:
    return request.model_dump_json(exclude_none=True, exclude_defaults=True)


def run_tool(tools: dict[str, BaseTool], call: ToolCall) -> str:
    tool = tools.get(call["name"])
    if tool is None:
        return f"Unknown tool {call['name']}"
    attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": call["name"]}
    try:
        with span(f"execute_tool {call['name']}", **attributes):
            return str(tool.invoke(call["args"]))
    except LookupError:
        raise
    except Exception as exc:
        logger.warning("Tool %s failed: %s", call["name"], exc)
        return f"Tool {call['name']} failed: {type(exc).__name__}"


def collect_evidence(
    agent: str,
    calls: Sequence[ToolCall],
    tools: Sequence[BaseTool],
    start_index: int,
    max_chars: int,
) -> list[Evidence]:
    by_name = {tool.name: tool for tool in tools}
    return [
        Evidence(
            id=f"S{start_index + offset}",
            agent=agent,
            tool=call["name"],
            query=", ".join(str(value) for value in call["args"].values() if value),
            text=run_tool(by_name, call)[:max_chars],
        )
        for offset, call in enumerate(calls, start=1)
    ]


def coverage_key(call: ToolCall) -> tuple[str, str]:
    args = call["args"]
    return call["name"], str(args.get("topic") or args.get("kind") or "")


def add_missing_coverage(
    calls: list[ToolCall], required: list[ToolCall]
) -> tuple[list[ToolCall], list[ToolCall]]:
    covered = {coverage_key(call) for call in calls}
    missing = [call for call in required if coverage_key(call) not in covered]
    return calls + missing, missing


def make_specialist_node(
    spec: SpecialistSpec, tools: Sequence[BaseTool], client: ChatClient, max_chars: int
) -> Callable:
    def specialist(state: PlanState) -> PlanState:
        request = state["request"]
        messages = [
            SystemMessage(spec.prompt.format(max_calls=spec.max_calls)),
            HumanMessage(f"Trip request: {describe_trip(request)}"),
        ]
        message, call = client.call_tools(messages, tools, node=spec.agent)
        model_calls = list(message.tool_calls)[: spec.max_calls]
        calls, missing = add_missing_coverage(model_calls, spec.required_calls(request))
        evidence = collect_evidence(spec.agent, calls, tools, len(state["evidence"]), max_chars)
        note = f"added required calls: {[coverage_key(c) for c in missing]}" if missing else ""
        step = Step(
            node=spec.agent, llm_calls=[call], tool_calls=[c["name"] for c in calls], note=note
        )
        return {"evidence": evidence, spec.done_flag: True, "steps": [step]}

    return specialist


def guide_call(place: str, topic: str, focus: str) -> ToolCall:
    return {"name": "search_guides", "args": {"place": place, "topic": topic, "focus": focus}}


def required_research_calls(request: TripRequest) -> list[ToolCall]:
    focus = " ".join(request.interests[:3])
    diet = " ".join(c.value for c in request.constraints if c.value in {"vegetarian", "vegan"})
    access = "wheelchair accessible" if Constraint.WHEELCHAIR in request.constraints else ""
    return [
        guide_call(request.destination, "see", f"{access} {focus}".strip()),
        guide_call(request.destination, "eat", diet),
        guide_call(request.destination, "sleep", f"{access} affordable".strip()),
    ]


def required_logistics_calls(request: TripRequest) -> list[ToolCall]:
    focus = f"from {request.origin}" if request.origin else ""
    if Constraint.NO_FLIGHTS in request.constraints:
        focus = f"{focus} by train or bus".strip()
    return [
        {"name": "get_weather_forecast", "args": {"city": request.destination}},
        {"name": "search_transport", "args": {"place": request.destination, "focus": focus}},
    ]


RESEARCHER = SpecialistSpec(
    "researcher", prompts.RESEARCHER, "researched", 4, required_research_calls
)
LOGISTICS = SpecialistSpec(
    "logistics", prompts.LOGISTICS, "logistics_done", 3, required_logistics_calls
)
