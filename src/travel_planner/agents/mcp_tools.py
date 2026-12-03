import asyncio
import json
import sys
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from travel_planner.domain.pricing import RateTable
from travel_planner.tools.places import SearchResult
from travel_planner.tools.weather import DailyForecast

SERVERS = {
    "travel": {
        "command": sys.executable,
        "args": ["-m", "travel_planner.mcp_servers.server"],
        "transport": "stdio",
    }
}


def as_text(result: Any) -> str:
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in result
        )
    return str(result)


class McpToolbox:
    def __init__(self, tools: dict[str, BaseTool]) -> None:
        self.tools = tools

    @classmethod
    def connect(cls, servers: dict[str, dict] | None = None) -> "McpToolbox":
        client = MultiServerMCPClient(servers or SERVERS)
        tools = asyncio.run(client.get_tools())
        return cls({tool.name: tool for tool in tools})

    def call(self, name: str, **args: Any) -> str:
        return as_text(asyncio.run(self.tools[name].ainvoke(args)))

    def lookup(self, place: str, topic: str, focus: str = "") -> str | None:
        return self.call("guides_search", place=place, topic=topic, focus=focus) or None

    def search(self, query: str) -> SearchResult:
        return SearchResult(query=query, provider="mcp", text=self.call("web_search", query=query))

    def forecast(self, city: str) -> list[DailyForecast]:
        return [
            DailyForecast.model_validate(day)
            for day in json.loads(self.call("weather_forecast", city=city) or "[]")
        ]

    def rates(self, base: str, quotes: set[str]) -> RateTable:
        return RateTable.model_validate_json(
            self.call("currency_rates", base=base, quotes=sorted(quotes))
        )
