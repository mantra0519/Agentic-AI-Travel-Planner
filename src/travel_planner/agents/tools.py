from collections.abc import Callable
from typing import Literal

from langchain_core.tools import BaseTool, tool

from travel_planner.tools.places import PlaceSearch
from travel_planner.tools.weather import DailyForecast

PlaceKind = Literal["attractions", "restaurants", "activities", "accommodation"]
ForecastFn = Callable[[str], list[DailyForecast]]


def format_forecast(city: str, days: list[DailyForecast]) -> str:
    if not days:
        return f"No forecast available for {city}."
    lines = [f"{d.day}: {d.temp_min_c:.0f} to {d.temp_max_c:.0f} C, {d.summary}" for d in days]
    return "\n".join([f"Forecast for {city}, next {len(days)} days only:", *lines])


def place_query(place: str, kind: str, focus: str) -> str:
    return " ".join(part for part in (focus.strip(), kind, "in", place) if part)


def make_research_tools(search: PlaceSearch) -> list[BaseTool]:
    @tool
    def search_places(place: str, kind: PlaceKind, focus: str = "") -> str:
        """Find places to visit, eat, do or stay in a destination. Use focus to narrow
        the search, for example 'vegetarian', 'wheelchair accessible' or 'museums'."""
        return search.search(place_query(place, kind, focus)).text

    return [search_places]


def make_logistics_tools(search: PlaceSearch, forecast: ForecastFn) -> list[BaseTool]:
    @tool
    def get_weather_forecast(city: str) -> str:
        """Daily weather forecast for a city. Covers at most the next five days."""
        return format_forecast(city, forecast(city))

    @tool
    def search_transport(place: str, focus: str = "") -> str:
        """How to get around a destination and how to reach it, for example 'train from
        Toronto', 'accessible public transport' or 'airport transfer'."""
        return search.search(place_query(place, "public transport and getting around", focus)).text

    return [get_weather_forecast, search_transport]
