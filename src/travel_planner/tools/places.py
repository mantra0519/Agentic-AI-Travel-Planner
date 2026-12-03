from typing import Any

from langchain_tavily import TavilySearch
from pydantic import BaseModel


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
    def search(self, query: str) -> SearchResult:
        return SearchResult(query=query, provider="tavily", text=str(tavily_answer(query)))
