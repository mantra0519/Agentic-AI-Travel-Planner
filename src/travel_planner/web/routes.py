import time
import uuid
from functools import cache
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse
from fastapi.templating import Jinja2Templates

from travel_planner.agents.nodes.review import ReviewDecision
from travel_planner.agents.state import initial_state
from travel_planner.api.errors import TravelPlannerException
from travel_planner.api.export import save_document
from travel_planner.api.plans import PlanNotFoundError, PlanView, stream_decision, stream_plan
from travel_planner.api.policy import (
    RATE_LIMIT,
    enforce_daily_cap,
    event_stream,
    limiter,
    plans,
    run_in_slot,
    screen,
    sse,
    streaming,
)
from travel_planner.core.settings import Settings
from travel_planner.evals.cassette import Cassette
from travel_planner.evals.run import build_service, plan_and_approve

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
RunKind = Literal["start", "edit"]
router = APIRouter(include_in_schema=False)
pending: dict[str, tuple[RunKind, str]] = {}


def page(request: Request, name: str, status_code: int = 200, **context: Any) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(request, name, context, status_code=status_code)


def footnotes(view: PlanView) -> dict[str, int]:
    sources = view.itinerary.sources if view.itinerary else []
    return {source.id: number for number, source in enumerate(sources, start=1)}


def redirect(plan_id: str) -> RedirectResponse:
    return RedirectResponse(f"/trips/{plan_id}", status_code=303)


@router.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return page(request, "index.html", examples=example_questions())


@router.post("/trips")
@limiter.limit(RATE_LIMIT)
async def new_trip(request: Request, question: str = Form(...)) -> Response:
    question = question.strip()[:500]
    try:
        if len(question) < 3:
            raise TravelPlannerException("Describe the trip in a few words.", status_code=400)
        screen(request, question, time.perf_counter())
        enforce_daily_cap(request)
    except TravelPlannerException as exc:
        return page(request, "index.html", exc.status_code, error=exc.message, question=question)
    plan_id = uuid.uuid4().hex
    pending[plan_id] = ("start", question)
    return redirect(plan_id)


@router.get("/trips/{plan_id}", response_class=HTMLResponse)
async def show_trip(request: Request, plan_id: str) -> HTMLResponse:
    if plan_id in pending:
        return page(request, "plan.html", plan_id=plan_id, running=True, plan=None)
    try:
        view = plans(request).get(plan_id)
    except PlanNotFoundError:
        return page(request, "index.html", 404, error="That trip does not exist.")
    return page(
        request, "plan.html", plan_id=plan_id, running=False, plan=view, notes=footnotes(view)
    )


@router.get("/trips/{plan_id}/events")
async def trip_events(request: Request, plan_id: str) -> StreamingResponse:
    run = pending.pop(plan_id, None)
    if run is None:
        return streaming(single(sse({"type": "done"})))
    kind, text = run
    service = plans(request)
    if kind == "start":
        events = stream_plan(service, plan_id, initial_state(text))
    else:
        events = stream_decision(service, plan_id, ReviewDecision(action="edit", instructions=text))
    return streaming(event_stream(events, text, time.perf_counter()))


async def single(message: str):
    yield message


@router.post("/trips/{plan_id}/approve")
@limiter.limit(RATE_LIMIT)
async def approve_trip(request: Request, plan_id: str) -> Response:
    try:
        view = await run_in_slot(plans(request).decide, plan_id, ReviewDecision(action="approve"))
    except TravelPlannerException as exc:
        return page(request, "index.html", exc.status_code, error=exc.message)
    if view.markdown:
        save_document(view.markdown)
    return redirect(plan_id)


@router.post("/trips/{plan_id}/edit")
@limiter.limit(RATE_LIMIT)
async def edit_trip(request: Request, plan_id: str, instructions: str = Form(...)) -> Response:
    instructions = instructions.strip()[:500]
    try:
        screen(request, instructions, time.perf_counter(), block_off_topic=False)
        enforce_daily_cap(request)
        if plans(request).get(plan_id).status != "awaiting_approval":
            raise TravelPlannerException("This trip is not waiting for changes.", status_code=409)
    except PlanNotFoundError:
        return page(request, "index.html", 404, error="That trip does not exist.")
    except TravelPlannerException as exc:
        return page(request, "index.html", exc.status_code, error=exc.message)
    pending[plan_id] = ("edit", instructions)
    return redirect(plan_id)


GOLDEN_PATH = Path("evals/golden.yaml")


@cache
def example_questions() -> dict[str, str]:
    if not GOLDEN_PATH.exists():
        return {}
    cases = yaml.safe_load(GOLDEN_PATH.read_text(encoding="utf-8"))
    return {
        case["id"]: case["question"]
        for case in cases
        if case["expect"]["outcome"] == "plan" and Cassette.load(case["id"]) is not None
    }


@cache
def example_view(case_id: str) -> PlanView:
    cassette = Cassette.load(case_id)
    service = build_service(cassette, live=False, settings=Settings(groq_api_key="replay"))
    return plan_and_approve(service, example_questions()[case_id])


@router.get("/examples/{case_id}", response_class=HTMLResponse)
async def show_example(request: Request, case_id: str) -> HTMLResponse:
    if case_id not in example_questions():
        return page(request, "index.html", 404, error="That example does not exist.")
    view = example_view(case_id)
    context = {"plan_id": case_id, "running": False, "plan": view, "notes": footnotes(view)}
    return page(request, "plan.html", example=example_questions()[case_id], **context)
