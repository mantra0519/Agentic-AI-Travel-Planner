import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

from dotenv import load_dotenv
from fastapi import Request
from fastapi.responses import StreamingResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.concurrency import iterate_in_threadpool

from travel_planner.api.errors import TravelPlannerException
from travel_planner.api.plans import (
    PlanConflictError,
    PlanFailedError,
    PlanNotFoundError,
    PlanService,
    PlanView,
)
from travel_planner.core.llm import ModelLoader
from travel_planner.core.log import request_id_var
from travel_planner.core.settings import get_settings
from travel_planner.guard.classifier import GuardDecision
from travel_planner.guard.labels import GuardLabel
from travel_planner.observability import usage as usage_tracker
from travel_planner.observability.tracing import estimated_cost

load_dotenv()
settings = get_settings()
limiter = Limiter(key_func=get_remote_address)
RATE_LIMIT = f"{settings.rate_limit_per_minute}/minute"
AGENT_SLOT_WAIT_SECONDS = 20
agent_semaphore = asyncio.Semaphore(settings.max_concurrent_agent_runs)


def is_dev_request(request: Request) -> bool:
    if not settings.dev_api_key:
        return False
    return request.headers.get("X-API-Key") == settings.dev_api_key


def plans(request: Request) -> PlanService:
    return request.app.state.plans


def elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


GUARD_MESSAGES = {
    GuardLabel.OFF_TOPIC: "I can only help with planning trips. Tell me where and for how long.",
    GuardLabel.INJECTION: "This request could not be processed.",
}


def screen(
    request: Request, text: str, start: float, block_off_topic: bool = True
) -> GuardDecision:
    decision: GuardDecision = request.app.state.guard.classify(text)
    blocked = decision.label == GuardLabel.INJECTION or (
        block_off_topic and decision.label == GuardLabel.OFF_TOPIC
    )
    if not blocked:
        return decision
    usage_tracker.log_request(
        request_id=request_id_var.get(),
        question=text,
        status="rejected",
        latency_ms=elapsed_ms(start),
        error=f"guard:{decision.label.value}:{decision.source}",
        guard_label=decision.label.value,
    )
    raise TravelPlannerException(GUARD_MESSAGES[decision.label], status_code=400)


def enforce_daily_cap(request: Request) -> None:
    if (
        settings.daily_request_cap is not None
        and not is_dev_request(request)
        and usage_tracker.count_llm_requests_today() >= settings.daily_request_cap
    ):
        raise TravelPlannerException(
            "Daily capacity reached - please try again tomorrow.", status_code=429
        )


async def run_in_slot[T](func: Callable[..., T], *args: Any) -> T:
    try:
        await asyncio.wait_for(agent_semaphore.acquire(), timeout=AGENT_SLOT_WAIT_SECONDS)
    except TimeoutError as exc:
        raise TravelPlannerException(
            "The travel planner is busy right now, please try again in a moment.",
            status_code=503,
            cause=exc,
        ) from exc
    try:
        loop = asyncio.get_running_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, func, *args), timeout=settings.agent_timeout_seconds
        )
    except TimeoutError as exc:
        raise TravelPlannerException(
            "The travel agent took too long to respond. Please try again.",
            status_code=504,
            cause=exc,
        ) from exc
    except PlanNotFoundError as exc:
        raise TravelPlannerException("Plan not found.", status_code=404) from exc
    except PlanConflictError as exc:
        message = "This plan is not awaiting approval."
        raise TravelPlannerException(message, status_code=409) from exc
    except PlanFailedError as exc:
        message = f"Planning failed. Plan id {exc.plan_id} keeps the partial state."
        raise TravelPlannerException(message, status_code=502, cause=exc) from exc
    finally:
        agent_semaphore.release()


async def tracked[T](question: str, start: float, work: Awaitable[T]) -> T:
    try:
        result = await work
    except TravelPlannerException as exc:
        log_outcome(question, start, "error", error=exc.message)
        raise
    except Exception as exc:
        log_outcome(question, start, "error", error=str(exc))
        raise TravelPlannerException(
            "Failed to generate travel plan.", status_code=500, cause=exc
        ) from exc
    return result


def usage_fields(view: PlanView) -> dict[str, Any]:
    model = ModelLoader(settings.model_provider).model_name()
    usage = view.usage
    return {
        "plan_id": view.plan_id,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": estimated_cost(model, usage.input_tokens, usage.output_tokens),
    }


def log_outcome(question: str, start: float, status: str, **extra: Any) -> None:
    usage_tracker.log_request(
        request_id=request_id_var.get(),
        question=question,
        status=status,
        latency_ms=elapsed_ms(start),
        **extra,
    )


def sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"


async def event_stream(
    events: Iterator[dict[str, Any]], question: str, start: float
) -> AsyncIterator[str]:
    try:
        await asyncio.wait_for(agent_semaphore.acquire(), timeout=AGENT_SLOT_WAIT_SECONDS)
    except TimeoutError:
        yield sse({"type": "error", "message": "The travel planner is busy, try again shortly."})
        return
    try:
        async for event in iterate_in_threadpool(events):
            if event["type"] == "plan":
                view = PlanView.model_validate(event["plan"])
                status = "error" if view.status == "failed" else "success"
                log_outcome(question, start, status, **usage_fields(view))
            yield sse(event)
    finally:
        agent_semaphore.release()


def streaming(events: AsyncIterator[str]) -> StreamingResponse:
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(events, media_type="text/event-stream", headers=headers)
