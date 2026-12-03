import os
import time
from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypeVar, get_args

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from travel_planner.core.config import load_config
from travel_planner.core.log import logger
from travel_planner.core.settings import Settings, get_settings

Provider = Literal["groq", "openai"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMCall(BaseModel):
    node: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    tool_calls: list[str] = []


class StructuredOutputError(RuntimeError):
    pass


SCHEMA_REJECTION_MARKERS = ("tool_use_failed", "json_validate_failed", "did not match schema")


def is_schema_rejection(exc: Exception) -> bool:
    text = str(exc)
    return any(marker in text for marker in SCHEMA_REJECTION_MARKERS)


class ChatClient(Protocol):
    model_name: str

    def structured(
        self, schema: type[SchemaT], messages: Sequence[BaseMessage], *, node: str
    ) -> tuple[SchemaT, LLMCall]: ...

    def call_tools(
        self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, node: str
    ) -> tuple[AIMessage, LLMCall]: ...


def record(node: str, model: str, message: AIMessage | None, started: float) -> LLMCall:
    usage = (message.usage_metadata if message else None) or {}
    return LLMCall(
        node=node,
        model=model,
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        latency_ms=int((time.perf_counter() - started) * 1000),
        tool_calls=[call["name"] for call in message.tool_calls] if message else [],
    )


StructuredMethod = Literal["json_schema", "function_calling"]


class LangChainChatClient:
    def __init__(
        self,
        model: BaseChatModel,
        model_name: str,
        max_tokens: int,
        method: StructuredMethod = "json_schema",
        strict: bool = True,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.method = method
        self.strict = strict

    def structured(
        self, schema: type[SchemaT], messages: Sequence[BaseMessage], *, node: str
    ) -> tuple[SchemaT, LLMCall]:
        runnable = self.model.bind(max_tokens=self.max_tokens).with_structured_output(
            schema, method=self.method, strict=self.strict, include_raw=True
        )
        attempt_messages = list(messages)
        for attempt in range(2):
            started = time.perf_counter()
            try:
                result = runnable.invoke(attempt_messages)
            except Exception as exc:
                if not is_schema_rejection(exc):
                    raise
                result = {"raw": None, "parsed": None, "parsing_error": str(exc)[:800]}
            call = record(node, self.model_name, result.get("raw"), started)
            if result.get("parsed") is not None:
                return result["parsed"], call
            error = result.get("parsing_error")
            logger.warning(
                "Structured output for %s failed (attempt %d): %s", node, attempt + 1, error
            )
            attempt_messages = [
                *messages,
                HumanMessage(f"Your previous output was invalid: {error}. Return valid output."),
            ]
        raise StructuredOutputError(f"{node}: model did not return a valid {schema.__name__}")

    def call_tools(
        self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, node: str
    ) -> tuple[AIMessage, LLMCall]:
        started = time.perf_counter()
        message = self.model.bind_tools(list(tools)).invoke(list(messages))
        return message, record(node, self.model_name, message, started)


class ModelLoader:
    def __init__(self, model_provider: str = "groq") -> None:
        if model_provider not in get_args(Provider):
            raise ValueError(f"Unsupported model provider: {model_provider}")
        self.model_provider = model_provider
        self.config = load_config()

    def model_name(self) -> str:
        return self.config["llm"][self.model_provider]["model_name"]

    def load_llm(self, settings: Settings | None = None) -> BaseChatModel:
        settings = settings or get_settings()
        model_name = self.model_name()
        logger.info("Loading LLM provider=%s model=%s", self.model_provider, model_name)
        common: dict[str, Any] = {
            "model": model_name,
            "max_tokens": settings.llm_max_tokens,
            "max_retries": settings.llm_max_retries,
        }
        if self.model_provider == "groq":
            if model_name.startswith("openai/gpt-oss"):
                common["reasoning_effort"] = settings.reasoning_effort
            return ChatGroq(api_key=os.getenv("GROQ_API_KEY"), **common)
        return ChatOpenAI(api_key=os.getenv("OPENAI_API_KEY"), **common)

    def load_client(self, settings: Settings | None = None) -> LangChainChatClient:
        settings = settings or get_settings()
        return LangChainChatClient(
            self.load_llm(settings),
            self.model_name(),
            settings.planner_max_tokens,
            settings.structured_output_method,
            settings.structured_output_strict,
        )
