import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.trace import Span, Status, StatusCode

from travel_planner.core.llm import LLMCall

SERVICE_NAME = "travel-planner"
USD_PER_M_TOKENS = {"openai/gpt-oss-120b": (0.33, 0.71), "openai/gpt-oss-20b": (0.17, 0.36)}
tracer = trace.get_tracer(SERVICE_NAME)


def configure_tracing(exporter: str | None = None) -> str:
    choice = exporter or os.getenv("TRACE_EXPORTER", "console")
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") and exporter is None:
        choice = "otlp"
    if choice == "none":
        return choice
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    if choice == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    else:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    return choice


def estimated_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = USD_PER_M_TOKENS.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


def record_llm_call(span: Span, call: LLMCall, provider: str) -> None:
    span.set_attributes(
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system": provider,
            "gen_ai.request.model": call.model,
            "gen_ai.usage.input_tokens": call.input_tokens,
            "gen_ai.usage.output_tokens": call.output_tokens,
            "travel.node": call.node,
            "travel.cost_usd": estimated_cost(call.model, call.input_tokens, call.output_tokens),
            "travel.tool_calls": call.tool_calls,
        }
    )


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    with tracer.start_as_current_span(name) as current:
        current.set_attributes({k: v for k, v in attributes.items() if v is not None})
        try:
            yield current
        except Exception as exc:
            current.record_exception(exc)
            current.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


def traced_node(name: str, node: Callable[[Any], dict]) -> Callable[[Any], dict]:
    @wraps(node)
    def run(state: Any) -> dict:
        with span(f"graph.node {name}", **{"travel.node": name}) as current:
            update = node(state)
            steps = update.get("steps", [])
            calls = [call for step in steps for call in step.llm_calls]
            current.set_attributes(
                {
                    "gen_ai.usage.input_tokens": sum(c.input_tokens for c in calls),
                    "gen_ai.usage.output_tokens": sum(c.output_tokens for c in calls),
                    "travel.llm_calls": len(calls),
                    "travel.tool_calls": [name for step in steps for name in step.tool_calls],
                }
            )
            return update

    return run


class TracingClient:
    def __init__(self, inner: Any, provider: str) -> None:
        self.inner, self.provider, self.model_name = inner, provider, inner.model_name

    def structured(self, schema: type, messages: Any, *, node: str) -> Any:
        with span(f"chat {self.model_name}", **{"gen_ai.output.type": "json"}) as current:
            output, call = self.inner.structured(schema, messages, node=node)
            record_llm_call(current, call, self.provider)
            return output, call

    def call_tools(self, messages: Any, tools: Any, *, node: str) -> Any:
        with span(f"chat {self.model_name}") as current:
            message, call = self.inner.call_tools(messages, tools, node=node)
            record_llm_call(current, call, self.provider)
            return message, call
