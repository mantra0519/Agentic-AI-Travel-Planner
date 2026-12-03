import operator
import re
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from travel_planner.core.llm import LLMCall
from travel_planner.domain.itinerary import Itinerary, ItineraryDraft, Source, SourceKind
from travel_planner.domain.trip import TripRequest

WIKIVOYAGE_URL = re.compile(r"https://en\.wikivoyage\.org/wiki/[^\s)]+")
PlanStatus = Literal["running", "needs_clarification", "awaiting_approval", "approved", "failed"]
Feasibility = Literal["feasible", "infeasible"]


class Evidence(BaseModel):
    id: str
    agent: str
    tool: str
    query: str
    text: str

    def to_source(self) -> Source:
        url = WIKIVOYAGE_URL.search(self.text)
        if url:
            title = self.text.split("\n", 1)[0].split(" (", 1)[0]
            return Source(id=self.id, kind=SourceKind.GUIDE, title=title[:200], url=url.group(0))
        kind = SourceKind.TOOL if self.tool == "get_weather_forecast" else SourceKind.WEB
        return Source(id=self.id, kind=kind, title=f"{self.tool}: {self.query}"[:200])


class Issue(BaseModel):
    code: str
    message: str
    severity: Literal["hard", "soft"] = "hard"


class Step(BaseModel):
    node: str
    llm_calls: list[LLMCall] = Field(default_factory=list)
    tool_calls: list[str] = Field(default_factory=list)
    note: str = ""


class PlanState(TypedDict, total=False):
    question: str
    status: PlanStatus
    message: str | None
    request: TripRequest
    evidence: Annotated[list[Evidence], operator.add]
    researched: bool
    logistics_done: bool
    feasibility: Feasibility
    pushback: str | None
    draft: ItineraryDraft | None
    itinerary: Itinerary | None
    issues: list[Issue]
    instructions: list[str]
    repair_round: int
    edit_round: int
    steps: Annotated[list[Step], operator.add]


def initial_state(question: str) -> PlanState:
    return PlanState(
        question=question,
        status="running",
        message=None,
        evidence=[],
        researched=False,
        logistics_done=False,
        feasibility="feasible",
        pushback=None,
        draft=None,
        itinerary=None,
        issues=[],
        instructions=[],
        repair_round=0,
        edit_round=0,
        steps=[],
    )
