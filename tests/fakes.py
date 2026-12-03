from collections.abc import Sequence
from datetime import date, time
from decimal import Decimal
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from travel_planner.agents.checkpoint import serializer
from travel_planner.agents.graph import GraphDeps, build_graph
from travel_planner.agents.nodes.critic import CriticReview
from travel_planner.agents.nodes.parse import RequestExtraction
from travel_planner.agents.nodes.planner import PlannerOutput
from travel_planner.agents.tools import make_logistics_tools, make_research_tools
from travel_planner.api.plans import PlanService
from travel_planner.core.llm import LLMCall
from travel_planner.core.settings import Settings
from travel_planner.domain.itinerary import Category, DayDraft, ItemDraft
from travel_planner.domain.money import Money
from travel_planner.domain.pricing import RateTable
from travel_planner.guard.classifier import GuardDecision
from travel_planner.guard.keywords import contains_prompt_injection
from travel_planner.guard.labels import GuardLabel
from travel_planner.tools.places import SearchResult
from travel_planner.tools.weather import DailyForecast

TODAY = date(2026, 12, 2)
FAKE_PLACES = "Sight 1, Sight 2, Sight 3, Sight 4, Sight 5, Hotel Lisboa Plaza, Ramiro, Metro"


class FakeChatClient:
    model_name = "fake-model"

    def __init__(
        self,
        structured: dict[str, list[BaseModel]] | None = None,
        tool_calls: dict[str, list[list[dict[str, Any]]]] | None = None,
    ) -> None:
        self.structured_outputs = {node: list(items) for node, items in (structured or {}).items()}
        self.tool_outputs = {node: list(items) for node, items in (tool_calls or {}).items()}
        self.calls: list[str] = []
        self.prompts: dict[str, list[str]] = {}

    def _record(self, node: str, messages: Sequence[BaseMessage]) -> None:
        self.calls.append(node)
        self.prompts.setdefault(node, []).append(str(messages[-1].content))

    def structured(
        self, schema: type[BaseModel], messages: Sequence[BaseMessage], *, node: str
    ) -> tuple[BaseModel, LLMCall]:
        self._record(node, messages)
        queue = self.structured_outputs.get(node)
        if not queue:
            raise AssertionError(f"unexpected structured call from {node}")
        output = queue.pop(0) if len(queue) > 1 else queue[0]
        assert isinstance(output, schema)
        return output, LLMCall(node=node, model=self.model_name, input_tokens=100, output_tokens=40)

    def call_tools(
        self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, node: str
    ) -> tuple[AIMessage, LLMCall]:
        self._record(node, messages)
        queue = self.tool_outputs.get(node) or [[]]
        calls = queue.pop(0) if len(queue) > 1 else queue[0]
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": c["name"], "args": c["args"], "id": f"call_{i}"}
                for i, c in enumerate(calls)
            ],
        )
        call = LLMCall(node=node, model=self.model_name, input_tokens=50, output_tokens=20)
        return message, call


class FakeGuides:
    def __init__(self) -> None:
        self.lookups: list[tuple[str, str, str]] = []

    def lookup(self, place: str, topic: str, focus: str = "") -> str | None:
        self.lookups.append((place, topic, focus))
        url = f"https://en.wikivoyage.org/wiki/{place}"
        header = f"Wikivoyage, {place} ({url}), CC BY-SA"
        return "\n".join([header, f"{topic} {focus}: {FAKE_PLACES}"])


class FakeSearch:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str) -> SearchResult:
        self.queries.append(query)
        return SearchResult(query=query, provider="fake", text=f"{query}: {FAKE_PLACES}")


def fake_forecast(city: str) -> list[DailyForecast]:
    return [DailyForecast(day=TODAY, temp_min_c=9, temp_max_c=15, summary="clear sky")]


def fake_rates(base: str, quotes: set[str]) -> RateTable:
    return RateTable(base=base, rates={"USD": Decimal("1.10"), "JPY": Decimal("160")}, as_of=TODAY)


def lisbon_extraction(**overrides: Any) -> RequestExtraction:
    fields = {
        "is_travel_request": True,
        "destination": "Lisbon",
        "num_days": 2,
        "adults": 2,
        "budget_amount": 500,
        "budget_currency": "EUR",
        "interests": ["food", "history"],
    }
    return RequestExtraction(**{**fields, **overrides})


def item(
    hour: int, place: str, amount: str, sources: list[str], category: Category = Category.SIGHT
) -> ItemDraft:
    cost = Money(amount=Decimal(amount), currency="EUR")
    return ItemDraft(
        start_time=time(hour), place=place, category=category, cost=cost, source_ids=sources
    )


def plan(
    day_cost: str = "40",
    sources: list[str] | None = None,
    days: int = 2,
    lodging: str = "100",
    first_sight: int = 1,
) -> PlannerOutput:
    cited = sources or ["S1"]
    stay = item(20, "Hotel Lisboa Plaza", lodging, ["S3"], Category.LODGING)
    return PlannerOutput(
        feasibility="feasible",
        days=[
            DayDraft(
                day_number=n,
                items=[item(10, f"Sight {first_sight + n - 1}", day_cost, cited)]
                + ([stay] if n == 1 else []),
            )
            for n in range(1, days + 1)
        ],
        assumptions=["Prices are 2026 estimates."],
    )


RESEARCH_CALLS = [
    {"name": "search_guides", "args": {"place": "Lisbon", "topic": "see", "focus": "history"}},
    {"name": "search_guides", "args": {"place": "Lisbon", "topic": "eat", "focus": ""}},
]
LOGISTICS_CALLS = [
    {"name": "get_weather_forecast", "args": {"city": "Lisbon"}},
    {"name": "search_transport", "args": {"place": "Lisbon", "focus": ""}},
]


def make_client(
    planner_outputs: list[PlannerOutput], **structured: list[BaseModel]
) -> FakeChatClient:
    outputs: dict[str, list[BaseModel]] = {
        "parse": [lisbon_extraction()],
        "planner": list(planner_outputs),
        "critic": [CriticReview()],
    }
    outputs.update(structured)
    return FakeChatClient(
        structured=outputs,
        tool_calls={"researcher": [RESEARCH_CALLS], "logistics": [LOGISTICS_CALLS]},
    )


def make_service(
    client: FakeChatClient,
    checkpointer: BaseCheckpointSaver | None = None,
    light_client: FakeChatClient | None = None,
    **setting_overrides: Any,
) -> PlanService:
    settings = Settings(groq_api_key="test", **setting_overrides)
    search = FakeSearch()
    deps = GraphDeps(
        client=client,
        research_tools=make_research_tools(FakeGuides(), search),
        logistics_tools=make_logistics_tools(FakeGuides(), search, fake_forecast),
        fetch_rates=fake_rates,
        settings=settings,
        today=lambda: TODAY,
        light_client=light_client,
    )
    return PlanService(build_graph(deps, checkpointer or InMemorySaver(serde=serializer())))


class ScriptedGuard:
    def classify(self, text: str) -> GuardDecision:
        if contains_prompt_injection(text):
            label = GuardLabel.INJECTION
        elif "capital of" in text.lower():
            label = GuardLabel.OFF_TOPIC
        else:
            label = GuardLabel.TRAVEL
        travel = label == GuardLabel.TRAVEL
        return GuardDecision(
            label=label, blocked=not travel, travel_probability=float(travel), source="scripted"
        )
