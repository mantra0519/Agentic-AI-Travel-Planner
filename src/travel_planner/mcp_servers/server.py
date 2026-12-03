import json
import os
from functools import cache

from mcp.server.fastmcp import FastMCP

from travel_planner.rag.guides import GuideSearch
from travel_planner.rag.retrieve import INDEX_DIR, Retriever
from travel_planner.tools.currency import fetch_rates
from travel_planner.tools.places import PlaceSearch
from travel_planner.tools.weather import WeatherForecastTool

mcp = FastMCP("travel-planner")


@cache
def guides() -> GuideSearch:
    try:
        return GuideSearch(Retriever.load(INDEX_DIR))
    except FileNotFoundError:
        return GuideSearch(None)


@cache
def weather() -> WeatherForecastTool:
    return WeatherForecastTool(os.environ.get("OPENWEATHERMAP_API_KEY"))


@mcp.tool()
def guides_search(place: str, topic: str, focus: str = "") -> str:
    """Search the Wikivoyage guide for a destination. topic is a guide section such as see,
    do, eat, drink, sleep, get in or get around. Returns an empty string if the destination
    is not in the index."""
    return guides().lookup(place, topic, focus) or ""


@mcp.tool()
def web_search(query: str) -> str:
    """Web search through Tavily, for things a travel guide does not cover."""
    return PlaceSearch().search(query).text


@mcp.tool()
def weather_forecast(city: str) -> str:
    """Daily forecast for a city (minimum and maximum in Celsius, main conditions), at most five
    days ahead."""
    return json.dumps([day.model_dump(mode="json") for day in weather().get_daily_forecast(city)])


@mcp.tool()
def currency_rates(base: str, quotes: list[str]) -> str:
    """ECB reference rates from Frankfurter: units of each quote currency per one unit of base."""
    return fetch_rates(base, set(quotes)).model_dump_json()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
