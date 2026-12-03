import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from travel_planner.agents.nodes.review import ReviewDecision
from travel_planner.api.errors import (
    TravelPlannerException,
    travel_planner_exception_handler,
    unhandled_exception_handler,
)
from travel_planner.api.export import save_document
from travel_planner.api.plans import (
    PlanNotFoundError,
    PlanService,
    PlanView,
    stream_decision,
    stream_start,
)
from travel_planner.api.policy import (
    RATE_LIMIT,
    enforce_daily_cap,
    event_stream,
    is_dev_request,
    limiter,
    log_outcome,
    plans,
    run_in_slot,
    screen,
    settings,
    streaming,
    tracked,
    usage_fields,
)
from travel_planner.api.wiring import build_plan_service
from travel_planner.core.log import logger, request_id_var
from travel_planner.guard.classifier import KeywordGuard, load_guard
from travel_planner.observability import usage as usage_tracker
from travel_planner.observability.tracing import configure_tracing, span
from travel_planner.web.routes import router as web_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Starting up: building plan graph (provider=%s)", settings.model_provider)
    logger.info("Tracing exporter: %s", configure_tracing())
    app.state.plans = build_plan_service(settings)
    app.state.guard = load_guard()
    if isinstance(app.state.guard, KeywordGuard):
        logger.warning("Guard model not found - falling back to the keyword guard.")
    if not settings.backend_api_key:
        logger.warning("BACKEND_API_KEY is not set - planning endpoints run with auth DISABLED.")
    if not settings.admin_api_key:
        logger.warning("ADMIN_API_KEY is not set - /admin/stats is DISABLED.")
    yield
    logger.info("Shutting down.")


app = FastAPI(lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_exception_handler(TravelPlannerException, travel_planner_exception_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)
app.add_middleware(SlowAPIMiddleware)
app.mount(
    "/static", StaticFiles(directory=Path(__file__).parents[1] / "web" / "static"), name="static"
)
app.include_router(web_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def add_request_id(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    request_id = str(uuid.uuid4())
    token = request_id_var.set(request_id)
    try:
        with span(f"{request.method} {request.url.path}", **{"http.request_id": request_id}):
            response = await call_next(request)
    finally:
        request_id_var.reset(token)
    response.headers["X-Request-ID"] = request_id
    return response


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Security(api_key_header)) -> None:
    if not settings.backend_api_key:
        return
    if not api_key:
        raise TravelPlannerException("Invalid or missing API key.", status_code=401)
    if secrets.compare_digest(api_key, settings.backend_api_key):
        return
    if settings.dev_api_key and secrets.compare_digest(api_key, settings.dev_api_key):
        return
    raise TravelPlannerException("Invalid or missing API key.", status_code=401)


async def verify_admin_key(api_key: str | None = Security(api_key_header)) -> None:
    if not settings.admin_api_key:
        raise TravelPlannerException(
            "Admin endpoint is disabled on this deployment.", status_code=403
        )
    if not api_key or not secrets.compare_digest(api_key, settings.admin_api_key):
        raise TravelPlannerException("Invalid or missing admin API key.", status_code=401)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)

    @field_validator("question")
    @classmethod
    def strip_and_validate(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("question must be at least 3 characters long")
        return value


class EditRequest(BaseModel):
    instructions: str = Field(..., min_length=3, max_length=500)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/admin/stats")
async def admin_stats(_: None = Depends(verify_admin_key)) -> dict[str, Any]:
    return usage_tracker.get_stats()


@app.post("/plans", status_code=201)
@limiter.limit(RATE_LIMIT, exempt_when=is_dev_request)
async def create_plan(
    request: Request, query: QueryRequest, _: None = Depends(verify_api_key)
) -> PlanView:
    start = time.perf_counter()
    screen(request, query.question, start)
    enforce_daily_cap(request)
    view = await tracked(query.question, start, run_in_slot(plans(request).start, query.question))
    log_outcome(query.question, start, "success", **usage_fields(view))
    return view


@app.get("/plans/{plan_id}")
async def get_plan(request: Request, plan_id: str, _: None = Depends(verify_api_key)) -> PlanView:
    try:
        return plans(request).get(plan_id)
    except PlanNotFoundError as exc:
        raise TravelPlannerException("Plan not found.", status_code=404) from exc


@app.post("/plans/{plan_id}/approve")
@limiter.limit(RATE_LIMIT, exempt_when=is_dev_request)
async def approve_plan(
    request: Request, plan_id: str, _: None = Depends(verify_api_key)
) -> PlanView:
    decision = ReviewDecision(action="approve")
    view = await run_in_slot(plans(request).decide, plan_id, decision)
    if view.status == "approved" and view.markdown:
        save_document(view.markdown)
    return view


@app.post("/plans/{plan_id}/edit")
@limiter.limit(RATE_LIMIT, exempt_when=is_dev_request)
async def edit_plan(
    request: Request, plan_id: str, edit: EditRequest, _: None = Depends(verify_api_key)
) -> PlanView:
    start = time.perf_counter()
    screen(request, edit.instructions, start, block_off_topic=False)
    enforce_daily_cap(request)
    decision = ReviewDecision(action="edit", instructions=edit.instructions)
    work = run_in_slot(plans(request).decide, plan_id, decision)
    view = await tracked(edit.instructions, start, work)
    log_outcome(edit.instructions, start, "success", **usage_fields(view))
    return view


def plan_and_approve(service: PlanService, question: str) -> PlanView:
    view = service.start(question)
    if view.status == "awaiting_approval":
        view = service.decide(view.plan_id, ReviewDecision(action="approve"))
    return view


@app.post("/query")
@limiter.limit(RATE_LIMIT, exempt_when=is_dev_request)
async def query_travel_agent(
    request: Request, query: QueryRequest, _: None = Depends(verify_api_key)
) -> dict[str, Any]:
    start = time.perf_counter()
    screen(request, query.question, start)
    enforce_daily_cap(request)
    work = run_in_slot(plan_and_approve, plans(request), query.question)
    view = await tracked(query.question, start, work)
    saved_path = save_document(view.markdown) if view.itinerary else None
    log_outcome(query.question, start, "success", saved_filename=saved_path, **usage_fields(view))
    return {
        "answer": view.markdown,
        "saved_as": saved_path,
        "request_id": request_id_var.get(),
        "plan_id": view.plan_id,
        "status": view.status,
        "itinerary": view.itinerary.model_dump(mode="json") if view.itinerary else None,
    }


@app.post("/plans/stream")
@limiter.limit(RATE_LIMIT, exempt_when=is_dev_request)
async def stream_new_plan(
    request: Request, query: QueryRequest, _: None = Depends(verify_api_key)
) -> StreamingResponse:
    start = time.perf_counter()
    screen(request, query.question, start)
    enforce_daily_cap(request)
    events = stream_start(plans(request), query.question)
    return streaming(event_stream(events, query.question, start))


@app.post("/plans/{plan_id}/edit/stream")
@limiter.limit(RATE_LIMIT, exempt_when=is_dev_request)
async def stream_plan_edit(
    request: Request, plan_id: str, edit: EditRequest, _: None = Depends(verify_api_key)
) -> StreamingResponse:
    start = time.perf_counter()
    screen(request, edit.instructions, start, block_off_topic=False)
    enforce_daily_cap(request)
    try:
        status = plans(request).get(plan_id).status
    except PlanNotFoundError as exc:
        raise TravelPlannerException("Plan not found.", status_code=404) from exc
    if status != "awaiting_approval":
        raise TravelPlannerException("This plan is not awaiting approval.", status_code=409)
    decision = ReviewDecision(action="edit", instructions=edit.instructions)
    events = stream_decision(plans(request), plan_id, decision)
    return streaming(event_stream(events, edit.instructions, start))
