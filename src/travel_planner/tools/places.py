from typing import Any

from langchain_google_community import GooglePlacesAPIWrapper, GooglePlacesTool
from langchain_tavily import TavilySearch
from pydantic import BaseModel

from travel_planner.core.log import logger

GOOGLE_EMPTY_MARKER = "did not find any places"


class SearchResult(BaseModel):
    query: str
    provider: str
    text: str


def tavily_answer(query: str) -> Any:
    result = TavilySearch(topic="general", include_answer="advanced").invoke({"query": query})
    if isinstance(result, dict) and result.get("answer"):
        return result["answer"]
    return result


class PlaceSearch:
    def __init__(self, google_api_key: str | None) -> None:
        self.google = (
            GooglePlacesTool(api_wrapper=GooglePlacesAPIWrapper(gplaces_api_key=google_api_key))
            if google_api_key
            else None
        )

    def _google(self, query: str) -> str | None:
        if self.google is None:
            return None
        try:
            result = self.google.run(query)
        except Exception as exc:
            logger.warning("Google Places failed for %r: %s", query, exc)
            return None
        if not result or GOOGLE_EMPTY_MARKER in result:
            return None
        return result

    def search(self, query: str) -> SearchResult:
        google_result = self._google(query)
        if google_result:
            return SearchResult(query=query, provider="google_places", text=google_result)
        return SearchResult(query=query, provider="tavily", text=str(tavily_answer(query)))
