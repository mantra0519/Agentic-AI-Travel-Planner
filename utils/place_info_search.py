from typing import Any

from langchain_google_community import GooglePlacesAPIWrapper, GooglePlacesTool
from langchain_tavily import TavilySearch


class GooglePlaceSearchTool:
    def __init__(self, api_key: str) -> None:
        self.places_wrapper = GooglePlacesAPIWrapper(gplaces_api_key=api_key)
        self.places_tool = GooglePlacesTool(api_wrapper=self.places_wrapper)

    def google_search_attractions(self, place: str) -> str:
        return self.places_tool.run(f"top attractive places in and around {place}")

    def google_search_restaurants(self, place: str) -> str:
        return self.places_tool.run(
            f"what are the top 10 restaurants and eateries in and around {place}?"
        )

    def google_search_activity(self, place: str) -> str:
        return self.places_tool.run(f"Activities in and around {place}")

    def google_search_transportation(self, place: str) -> str:
        return self.places_tool.run(
            f"What are the different modes of transportations available in {place}"
        )


def tavily_answer(query: str) -> Any:
    result = TavilySearch(topic="general", include_answer="advanced").invoke({"query": query})
    if isinstance(result, dict) and result.get("answer"):
        return result["answer"]
    return result


class TavilyPlaceSearchTool:
    def tavily_search_attractions(self, place: str) -> Any:
        return tavily_answer(f"top attractive places in and around {place}")

    def tavily_search_restaurants(self, place: str) -> Any:
        return tavily_answer(f"what are the top 10 restaurants and eateries in and around {place}.")

    def tavily_search_activity(self, place: str) -> Any:
        return tavily_answer(f"activities in and around {place}")

    def tavily_search_transportation(self, place: str) -> Any:
        return tavily_answer(
            f"What are the different modes of transportations available in {place}"
        )
