import json
from unittest.mock import MagicMock, patch

import anyio
from fakes import FakeGuides
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.shared.memory import create_connected_server_and_client_session

from travel_planner.agents.mcp_tools import McpToolbox, as_text
from travel_planner.mcp_servers import server

EXPECTED_TOOLS = {"guides_search", "web_search", "weather_forecast", "currency_rates"}


def http_response(payload: object) -> MagicMock:
    response = MagicMock(status_code=200)
    response.json.return_value = payload
    return response


FORECAST = {
    "list": [
        {
            "dt_txt": "2026-12-02 12:00:00",
            "main": {"temp_min": 9, "temp_max": 15, "temp": 12},
            "weather": [{"description": "clear sky"}],
        }
    ]
}
RATES = [{"date": "2026-12-02", "base": "EUR", "quote": "USD", "rate": 1.08}]


def fake_http_get(url: str, **_: object) -> MagicMock:
    return http_response(FORECAST if "openweathermap" in url else RATES)


async def call_every_tool() -> dict[str, str]:
    async with create_connected_server_and_client_session(server.mcp._mcp_server) as session:
        listed = {tool.name for tool in (await session.list_tools()).tools}
        assert listed == EXPECTED_TOOLS
        tools = {tool.name: tool for tool in await load_mcp_tools(session)}
        calls = {
            "guides_search": {"place": "Lisbon", "topic": "eat", "focus": "vegetarian"},
            "web_search": {"query": "events in Lisbon"},
            "weather_forecast": {"city": "Lisbon"},
            "currency_rates": {"base": "EUR", "quotes": ["USD"]},
        }
        return {name: as_text(await tools[name].ainvoke(args)) for name, args in calls.items()}


def test_server_lists_and_runs_every_tool_through_the_langchain_adapter() -> None:
    with (
        patch.object(server, "guides", return_value=FakeGuides()),
        patch("travel_planner.tools.places.tavily_answer", return_value="Fado festival"),
        patch("requests.get", side_effect=fake_http_get),
    ):
        results = anyio.run(call_every_tool)

    assert "Wikivoyage, Lisbon" in results["guides_search"]
    assert results["web_search"] == "Fado festival"
    assert json.loads(results["weather_forecast"])[0]["summary"] == "clear sky"
    assert json.loads(results["currency_rates"])["rates"] == {"USD": "1.08"}


def test_toolbox_parses_tool_results_into_domain_types() -> None:
    tools = {
        "weather_forecast": MagicMock(),
        "currency_rates": MagicMock(),
        "guides_search": MagicMock(),
    }
    day = {"day": "2026-12-02", "temp_min_c": 9, "temp_max_c": 15, "summary": "clear sky"}

    async def forecast(_: dict) -> list[dict]:
        return [{"type": "text", "text": json.dumps([day])}]

    async def rates(_: dict) -> str:
        return json.dumps({"base": "EUR", "rates": {"USD": "1.08"}, "as_of": "2026-12-02"})

    async def guides(_: dict) -> str:
        return ""

    tools["weather_forecast"].ainvoke = forecast
    tools["currency_rates"].ainvoke = rates
    tools["guides_search"].ainvoke = guides
    toolbox = McpToolbox(tools)

    assert toolbox.forecast("Lisbon")[0].summary == "clear sky"
    assert str(toolbox.rates("EUR", {"USD"}).rates["USD"]) == "1.08"
    assert toolbox.lookup("Atlantis", "see") is None


def test_stdio_server_starts_and_exposes_namespaced_tools() -> None:
    toolbox = McpToolbox.connect()
    assert set(toolbox.tools) == EXPECTED_TOOLS
