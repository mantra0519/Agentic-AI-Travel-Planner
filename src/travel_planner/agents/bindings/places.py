import os
from collections.abc import Callable

from dotenv import load_dotenv
from langchain_core.tools import BaseTool, tool

from travel_planner.core.cache import ttl_cache
from travel_planner.core.log import logger
from travel_planner.core.settings import get_settings
from travel_planner.tools.places import GooglePlaceSearchTool, TavilyPlaceSearchTool

Lookup = Callable[[str], object]


class PlaceSearchTool:
    def __init__(self) -> None:
        load_dotenv()
        self.google_api_key = os.environ.get("GPLACES_API_KEY")
        self.google_places_search = (
            GooglePlaceSearchTool(self.google_api_key) if self.google_api_key else None
        )
        self.tavily_search = TavilyPlaceSearchTool()
        self.cache_ttl = get_settings().cache_ttl_seconds
        self.place_search_tool_list = self._setup_tools()

    def _google(self, method: str) -> Lookup | None:
        if self.google_places_search is None:
            return None
        return getattr(self.google_places_search, method)

    def _search(
        self, place: str, topic: str, google_lookup: Lookup | None, tavily_lookup: Lookup
    ) -> str | None:
        if google_lookup is None:
            return f"Following are the {topic} of {place}: {tavily_lookup(place)}"
        try:
            result = google_lookup(place)
            if result:
                return f"Following are the {topic} of {place} as suggested by google: {result}"
        except Exception as exc:
            logger.warning("Google Places %s lookup failed for %s: %s", topic, place, exc)
            return (
                f"Google Places was unavailable, so here are the {topic} of {place} "
                f"via web search: {tavily_lookup(place)}"
            )
        return None

    def _setup_tools(self) -> list[BaseTool]:
        tavily = self.tavily_search

        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def search_attractions(place: str) -> str | None:
            """Search attractions of a place"""
            return self._search(
                place,
                "attractions",
                self._google("google_search_attractions"),
                tavily.tavily_search_attractions,
            )

        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def search_restaurants(place: str) -> str | None:
            """Search restaurants of a place"""
            return self._search(
                place,
                "restaurants",
                self._google("google_search_restaurants"),
                tavily.tavily_search_restaurants,
            )

        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def search_activities(place: str) -> str | None:
            """Search activities of a place"""
            return self._search(
                place,
                "activities",
                self._google("google_search_activity"),
                tavily.tavily_search_activity,
            )

        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def search_transportation(place: str) -> str | None:
            """Search transportation of a place"""
            return self._search(
                place,
                "modes of transportation",
                self._google("google_search_transportation"),
                tavily.tavily_search_transportation,
            )

        return [search_attractions, search_restaurants, search_activities, search_transportation]
