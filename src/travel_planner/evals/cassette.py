import json
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from travel_planner.core.llm import ChatClient, LLMCall
from travel_planner.domain.pricing import RateTable
from travel_planner.tools.places import SearchResult
from travel_planner.tools.weather import DailyForecast

CASSETTE_DIR = Path("evals/cassettes")


class Cassette(BaseModel):
    case_id: str
    recorded_on: date
    latency_s: float = 0.0
    llm: list[dict[str, Any]] = Field(default_factory=list)
    tools: dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def path(case_id: str) -> Path:
        return CASSETTE_DIR / f"{case_id}.json"

    @classmethod
    def load(cls, case_id: str) -> "Cassette | None":
        path = cls.path(case_id)
        return cls.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None

    def save(self) -> None:
        CASSETTE_DIR.mkdir(parents=True, exist_ok=True)
        self.path(self.case_id).write_text(self.model_dump_json(indent=1), encoding="utf-8")


def tool_key(name: str, *args: Any) -> str:
    return json.dumps([name, *[sorted(a) if isinstance(a, set) else a for a in args]])


class RecordingClient:
    def __init__(self, inner: ChatClient, cassette: Cassette) -> None:
        self.inner, self.cassette, self.model_name = inner, cassette, inner.model_name

    def structured(self, schema: type, messages: Sequence[BaseMessage], *, node: str):
        output, call = self.inner.structured(schema, messages, node=node)
        entry = {"node": node, "output": output.model_dump(mode="json"), "call": call.model_dump()}
        self.cassette.llm.append(entry)
        return output, call

    def call_tools(self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, node: str):
        message, call = self.inner.call_tools(messages, tools, node=node)
        calls = [{"name": c["name"], "args": c["args"]} for c in message.tool_calls]
        self.cassette.llm.append({"node": node, "output": calls, "call": call.model_dump()})
        return message, call


class ReplayClient:
    model_name = "replay"

    def __init__(self, cassette: Cassette) -> None:
        self.entries = list(cassette.llm)

    def _next(self, node: str) -> dict[str, Any]:
        if not self.entries or self.entries[0]["node"] != node:
            raise LookupError(f"cassette has no next call for {node}; re-record this case")
        return self.entries.pop(0)

    def structured(self, schema: type, messages: Sequence[BaseMessage], *, node: str):
        entry = self._next(node)
        return schema.model_validate(entry["output"]), LLMCall(**entry["call"])

    def call_tools(self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, node: str):
        entry = self._next(node)
        calls = [{**call, "id": f"replay_{i}"} for i, call in enumerate(entry["output"])]
        return AIMessage(content="", tool_calls=calls), LLMCall(**entry["call"])


class ToolTape:
    def __init__(self, cassette: Cassette, live: bool, **real: Callable) -> None:
        self.cassette, self.live, self.real = cassette, live, real

    def _call(self, name: str, *args: Any) -> Any:
        key = tool_key(name, *args)
        if not self.live:
            if key not in self.cassette.tools:
                raise LookupError(f"cassette has no {name}{args}; re-record this case")
            return self.cassette.tools[key]
        result = self.real[name](*args)
        self.cassette.tools[key] = serialise(result)
        return self.cassette.tools[key]

    def lookup(self, place: str, topic: str, focus: str = "") -> str | None:
        return self._call("guides", place, topic, focus)

    def search(self, query: str) -> SearchResult:
        return SearchResult.model_validate(self._call("search", query))

    def forecast(self, city: str) -> list[DailyForecast]:
        return [DailyForecast.model_validate(day) for day in self._call("forecast", city)]

    def rates(self, base: str, quotes: set[str]) -> RateTable:
        return RateTable.model_validate(self._call("rates", base, quotes))


def serialise(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [serialise(item) for item in value]
    return value
