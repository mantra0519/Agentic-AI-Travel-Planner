import sqlite3
from enum import Enum
from pathlib import Path
from types import ModuleType

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel

from travel_planner.agents import state
from travel_planner.core import llm
from travel_planner.domain import itinerary, money, pricing, trip

SQLITE_PREFIX = "sqlite:///"
STATE_MODULES: tuple[ModuleType, ...] = (state, llm, itinerary, money, pricing, trip)


def state_types(modules: tuple[ModuleType, ...] = STATE_MODULES) -> list[tuple[str, str]]:
    return [
        (module.__name__, name)
        for module in modules
        for name, obj in vars(module).items()
        if isinstance(obj, type)
        and obj.__module__ == module.__name__
        and issubclass(obj, BaseModel | Enum)
    ]


def serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=state_types())


def make_checkpointer(url: str) -> BaseCheckpointSaver:
    if url == "memory":
        return InMemorySaver(serde=serializer())
    if url.startswith(SQLITE_PREFIX):
        path = Path(url.removeprefix(SQLITE_PREFIX))
        path.parent.mkdir(parents=True, exist_ok=True)
        return SqliteSaver(sqlite3.connect(path, check_same_thread=False), serde=serializer())
    if url.startswith(("postgres://", "postgresql://")):
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
        except ImportError as exc:
            raise RuntimeError("install langgraph-checkpoint-postgres to use Postgres") from exc
        saver = PostgresSaver.from_conn_string(url).__enter__()
        saver.serde = serializer()
        saver.setup()
        return saver
    raise ValueError(f"unsupported CHECKPOINT_URL: {url}")
