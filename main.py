import asyncio
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from agent.agentic_workflow import GraphBuilder
from exception.exceptiohandling import (
    TravelPlannerException,
    travel_planner_exception_handler,
    unhandled_exception_handler,
)
from logger.logging import logger, request_id_var
from utils import usage_tracker
from utils.guardrails import contains_prompt_injection
from utils.save_to_document import save_document
from utils.settings import get_settings

load_dotenv()
settings = get_settings()

limiter = Limiter(key_func=get_remote_address)

# Caps how many agent runs may call the LLM at the same time, regardless of
# caller - protects Groq's shared token-per-minute budget from concurrent
# requests colliding on it. Applies even to dev-key requests; it's physics,
# not policy.
_agent_semaphore = asyncio.Semaphore(settings.max_concurrent_agent_runs)
_AGENT_SLOT_WAIT_SECONDS = 20


def _is_dev_request(request: Request) -> bool:
    """Requests authenticated with DEV_API_KEY skip rate limiting and the daily
    cap - both are abuse/cost policy, not real-time capacity constraints."""
    if not settings.dev_api_key:
        return False
    return request.headers.get("X-API-Key") == settings.dev_api_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up: building agent graph (provider=%s)", settings.model_provider)
    graph_builder = GraphBuilder(model_provider=settings.model_provider)
    app.state.react_app = graph_builder()

    try:
        png_graph = app.state.react_app.get_graph().draw_mermaid_png()
        with open("my_graph.png", "wb") as f:
            f.write(png_graph)
        logger.info("Graph diagram saved as my_graph.png")
    except Exception:
        logger.warning("Could not render graph diagram (non-fatal)", exc_info=True)

    if not settings.backend_api_key:
        logger.warning("BACKEND_API_KEY is not set - /query is running with auth DISABLED.")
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    token = request_id_var.set(request_id)
    try:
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


def _invoke_agent_with_retry(react_app, messages: dict, attempts: int = 2):
    """Groq's tool-calling models occasionally finish with an empty final message
    (or reject the request outright) on a given attempt; retrying once resolves
    most cases without surfacing a blank plan to the user."""
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            output = react_app.invoke(messages)
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Agent invocation failed on attempt %d/%d: %s", attempt + 1, attempts, exc
            )
            if attempt < attempts - 1:
                # An immediate retry after a rate-limit error just fails again; give the
                # token bucket a moment to refill before trying once more.
                is_rate_limited = "rate_limit" in str(exc).lower() or " 429" in str(exc)
                time.sleep(5 if is_rate_limited else 1)
            continue

        if isinstance(output, dict) and "messages" in output:
            content = output["messages"][-1].content
        else:
            content = str(output)

        if content and content.strip():
            return output

        last_exc = RuntimeError("Agent returned an empty response")
        logger.warning("Agent returned empty content on attempt %d/%d", attempt + 1, attempts)
        if attempt < attempts - 1:
            time.sleep(1)

    raise last_exc


_LEAKED_TOOL_CALL_PATTERN = re.compile(r"<function=\w+>.*?</function>\s*", re.DOTALL)


def _strip_leaked_tool_call_syntax(text: str) -> str:
    """Some models occasionally leak their native tool-calling syntax as plain
    text instead of actually invoking the tool. Strip it defensively so it
    never reaches the user, regardless of whether the prompt guard holds."""
    if "<function=" not in text:
        return text
    cleaned = _LEAKED_TOOL_CALL_PATTERN.sub("", text)
    # Collapse now-empty bullet lines left behind (e.g. "* \n") and excess blank lines.
    cleaned = re.sub(r"^[ \t]*[-*][ \t]*$\n?", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)

    @field_validator("question")
    @classmethod
    def strip_and_validate(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("question must be at least 3 characters long")
        return value


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/admin/stats")
async def admin_stats(_: None = Depends(verify_admin_key)):
    return usage_tracker.get_stats()


@app.post("/query")
@limiter.limit(f"{settings.rate_limit_per_minute}/minute", exempt_when=_is_dev_request)
async def query_travel_agent(
    request: Request,
    query: QueryRequest,
    _: None = Depends(verify_api_key),
):
    request_id = request_id_var.get()
    start = time.perf_counter()

    if contains_prompt_injection(query.question):
        usage_tracker.log_request(
            request_id=request_id,
            question=query.question,
            status="rejected",
            latency_ms=int((time.perf_counter() - start) * 1000),
            error="prompt injection heuristic triggered",
        )
        raise TravelPlannerException("This question could not be processed.", status_code=400)

    if (
        settings.daily_request_cap is not None
        and not _is_dev_request(request)
        and usage_tracker.count_llm_requests_today() >= settings.daily_request_cap
    ):
        raise TravelPlannerException(
            "Daily capacity reached - please try again tomorrow.", status_code=429
        )

    try:
        messages = {"messages": [query.question]}
        loop = asyncio.get_running_loop()

        try:
            await asyncio.wait_for(_agent_semaphore.acquire(), timeout=_AGENT_SLOT_WAIT_SECONDS)
        except TimeoutError as exc:
            raise TravelPlannerException(
                "The travel planner is busy right now, please try again in a moment.",
                status_code=503,
                cause=exc,
            ) from exc

        try:
            try:
                output = await asyncio.wait_for(
                    loop.run_in_executor(
                        None, _invoke_agent_with_retry, request.app.state.react_app, messages
                    ),
                    timeout=settings.agent_timeout_seconds,
                )
            except TimeoutError as exc:
                raise TravelPlannerException(
                    "The travel agent took too long to respond. Please try again.",
                    status_code=504,
                    cause=exc,
                ) from exc
        finally:
            _agent_semaphore.release()

        if isinstance(output, dict) and "messages" in output:
            final_output = output["messages"][-1].content
        else:
            final_output = str(output)

        final_output = _strip_leaked_tool_call_syntax(final_output)

        saved_path = save_document(final_output)
        latency_ms = int((time.perf_counter() - start) * 1000)

        usage_tracker.log_request(
            request_id=request_id,
            question=query.question,
            status="success",
            latency_ms=latency_ms,
            saved_filename=saved_path,
        )

        return {"answer": final_output, "saved_as": saved_path, "request_id": request_id}

    except TravelPlannerException as exc:
        usage_tracker.log_request(
            request_id=request_id,
            question=query.question,
            status="error",
            latency_ms=int((time.perf_counter() - start) * 1000),
            error=exc.message,
        )
        raise
    except Exception as exc:
        usage_tracker.log_request(
            request_id=request_id,
            question=query.question,
            status="error",
            latency_ms=int((time.perf_counter() - start) * 1000),
            error=str(exc),
        )
        raise TravelPlannerException(
            "Failed to generate travel plan.", status_code=500, cause=exc
        ) from exc
