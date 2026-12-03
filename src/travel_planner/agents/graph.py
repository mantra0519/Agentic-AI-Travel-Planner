from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from travel_planner.agents.nodes.budget import RateFetcher, make_budget
from travel_planner.agents.nodes.critic import make_critic
from travel_planner.agents.nodes.parse import make_parse_node
from travel_planner.agents.nodes.planner import make_planner
from travel_planner.agents.nodes.review import make_review, mark_awaiting
from travel_planner.agents.nodes.specialists import LOGISTICS, RESEARCHER, make_specialist_node
from travel_planner.agents.state import PlanState
from travel_planner.core.llm import ChatClient
from travel_planner.core.settings import Settings
from travel_planner.observability.tracing import traced_node


@dataclass(frozen=True)
class GraphDeps:
    client: ChatClient
    research_tools: Sequence[BaseTool]
    logistics_tools: Sequence[BaseTool]
    fetch_rates: RateFetcher
    settings: Settings
    today: Callable[[], date] = date.today
    light_client: ChatClient | None = None


def after_parse(state: PlanState) -> Literal["supervisor", "__end__"]:
    return END if state.get("status") == "needs_clarification" else "supervisor"


def supervisor(state: PlanState) -> PlanState:
    return {}


def route(state: PlanState) -> Literal["researcher", "logistics", "planner"]:
    if not state.get("researched"):
        return "researcher"
    if not state.get("logistics_done"):
        return "logistics"
    return "planner"


def after_critic(state: PlanState) -> Literal["planner", "await_approval"]:
    return "planner" if state.get("instructions") else "await_approval"


def after_review(state: PlanState) -> Literal["planner", "__end__"]:
    return "planner" if state.get("status") == "running" else END


class TracedGraph(StateGraph):
    def add_node(self, name: str, action: Callable, **kwargs: object) -> "TracedGraph":
        return super().add_node(name, traced_node(name, action), **kwargs)


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver | None) -> CompiledStateGraph:
    settings = deps.settings
    graph = TracedGraph(PlanState)
    light = deps.light_client or deps.client
    graph.add_node("parse", make_parse_node(light, deps.today))
    graph.add_node("supervisor", supervisor)
    graph.add_node(
        "researcher",
        make_specialist_node(RESEARCHER, deps.research_tools, light, settings.evidence_chars),
    )
    graph.add_node(
        "logistics",
        make_specialist_node(LOGISTICS, deps.logistics_tools, light, settings.evidence_chars),
    )
    graph.add_node("planner", make_planner(deps.client))
    graph.add_node("budget", make_budget(deps.fetch_rates, settings.default_currency))
    graph.add_node("critic", make_critic(light, settings))
    graph.add_node("await_approval", mark_awaiting)
    graph.add_node("human_review", make_review(settings.max_edit_rounds))

    graph.add_edge(START, "parse")
    graph.add_conditional_edges("parse", after_parse)
    graph.add_conditional_edges("supervisor", route)
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("logistics", "supervisor")
    graph.add_edge("planner", "budget")
    graph.add_edge("budget", "critic")
    graph.add_conditional_edges("critic", after_critic)
    graph.add_edge("await_approval", "human_review")
    graph.add_conditional_edges("human_review", after_review)
    return graph.compile(checkpointer=checkpointer)
