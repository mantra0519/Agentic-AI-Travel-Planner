from collections.abc import Callable
from typing import Protocol

from langchain_core.tools import BaseTool, tool

from travel_planner.rag.guides import Topic
from travel_planner.tools.places import SearchResult
from travel_planner.tools.weather import DailyForecast

ForecastFn = Callable[[str], list[DailyForecast]]


class Guides(Protocol):
    def lookup(self, place: str, topic: str, focus: str = "") -> str | None: ...


class Web(Protocol):
    def search(self, query: str) -> SearchResult: ...


def format_forecast(city: str, days: list[DailyForecast]) -> str:
    if not days:
        return f"No forecast available for {city}."
    lines = [f"{d.day}: {d.temp_min_c:.0f} to {d.temp_max_c:.0f} C, {d.summary}" for d in days]
    return "\n".join([f"Forecast for {city}, next {len(days)} days only:", *lines])


def joined(*parts: str) -> str:
    return " ".join(part.strip() for part in parts if part and part.strip())


def guide_or_web(guides: Guides, web: Web, place: str, topic: str, focus: str) -> str:
    found = guides.lookup(place, topic, focus)
    if found:
        return found
    return web.search(joined(focus, topic, "in", place)).text


def make_research_tools(guides: Guides, web: Web) -> list[BaseTool]:
    @tool
    def search_guides(place: str, topic: Topic, focus: str = "") -> str:
        """Search the Wikivoyage travel guide for a destination. topic picks the guide section
        (see, do, eat, drink, sleep). Use focus to narrow it, for example 'vegetarian',
        'wheelchair accessible' or 'museums'."""
        return guide_or_web(guides, web, place, topic, focus)

    @tool
    def search_web(place: str, query: str) -> str:
        """Web search for something the travel guide does not cover, such as a specific
        event or a current price."""
        return web.search(joined(query, "in", place)).text

    return [search_guides, search_web]


def make_logistics_tools(guides: Guides, web: Web, forecast: ForecastFn) -> list[BaseTool]:
    @tool
    def get_weather_forecast(city: str) -> str:
        """Daily weather forecast for a city. Covers at most the next five days."""
        return format_forecast(city, forecast(city))

    @tool
    def search_transport(place: str, focus: str = "") -> str:
        """How to reach a destination and get around it, for example 'train from Toronto',
        'accessible public transport' or 'airport transfer'."""
        topic = "get in" if "from" in focus.lower() else "get around"
        return guide_or_web(guides, web, place, topic, focus)

    return [get_weather_forecast, search_transport]
