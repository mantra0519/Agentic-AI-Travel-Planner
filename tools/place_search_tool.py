import os
from utils.place_info_search import GooglePlaceSearchTool, TavilyPlaceSearchTool
from utils.cache import ttl_cache
from utils.settings import get_settings
from logger.logging import logger
from typing import List
from langchain.tools import tool
from dotenv import load_dotenv

class PlaceSearchTool:
    def __init__(self):
        load_dotenv()
        self.google_api_key = os.environ.get("GPLACES_API_KEY")
        self.google_places_search = (
            GooglePlaceSearchTool(self.google_api_key)
            if self.google_api_key
            else None
        )
        self.tavily_search = TavilyPlaceSearchTool()
        self.cache_ttl = get_settings().cache_ttl_seconds
        self.place_search_tool_list = self._setup_tools()

    def _setup_tools(self) -> List:
        """Setup all tools for the place search tool"""
        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def search_attractions(place:str) -> str:
            """Search attractions of a place"""
            if self.google_places_search is None:
                attraction_result = self.tavily_search.tavily_search_attractions(place)
                return f"Following are the attractions of {place}: {attraction_result}"
            try:
                attraction_result = self.google_places_search.google_search_attractions(place)
                if attraction_result:
                    return f"Following are the attractions of {place} as suggested by google: {attraction_result}"
            except Exception as e:
                # Never embed the raw exception in model/user-facing text - Google API
                # errors can include the request URL with the API key as a query param.
                logger.warning("Google Places attractions lookup failed for %s: %s", place, e)
                tavily_result = self.tavily_search.tavily_search_attractions(place)
                return f"Google Places was unavailable, so here are the attractions of {place} via web search: {tavily_result}"
        
        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def search_restaurants(place:str) -> str:
            """Search restaurants of a place"""
            if self.google_places_search is None:
                restaurants_result = self.tavily_search.tavily_search_restaurants(place)
                return f"Following are the restaurants of {place}: {restaurants_result}"
            try:
                restaurants_result = self.google_places_search.google_search_restaurants(place)
                if restaurants_result:
                    return f"Following are the restaurants of {place} as suggested by google: {restaurants_result}"
            except Exception as e:
                logger.warning("Google Places restaurants lookup failed for %s: %s", place, e)
                tavily_result = self.tavily_search.tavily_search_restaurants(place)
                return f"Google Places was unavailable, so here are the restaurants of {place} via web search: {tavily_result}"
        
        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def search_activities(place:str) -> str:
            """Search activities of a place"""
            if self.google_places_search is None:
                activity_result = self.tavily_search.tavily_search_activity(place)
                return f"Following are the activities of {place}: {activity_result}"
            try:
                restaurants_result = self.google_places_search.google_search_activity(place)
                if restaurants_result:
                    return f"Following are the activities in and around {place} as suggested by google: {restaurants_result}"
            except Exception as e:
                logger.warning("Google Places activities lookup failed for %s: %s", place, e)
                tavily_result = self.tavily_search.tavily_search_activity(place)
                return f"Google Places was unavailable, so here are the activities of {place} via web search: {tavily_result}"
        
        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def search_transportation(place:str) -> str:
            """Search transportation of a place"""
            if self.google_places_search is None:
                transportation_result = self.tavily_search.tavily_search_transportation(place)
                return f"Following are the modes of transportation available in {place}: {transportation_result}"
            try:
                restaurants_result = self.google_places_search.google_search_transportation(place)
                if restaurants_result:
                    return f"Following are the modes of transportation available in {place} as suggested by google: {restaurants_result}"
            except Exception as e:
                logger.warning("Google Places transportation lookup failed for %s: %s", place, e)
                tavily_result = self.tavily_search.tavily_search_transportation(place)
                return f"Google Places was unavailable, so here are the modes of transportation available in {place} via web search: {tavily_result}"
        
        return [search_attractions, search_restaurants, search_activities, search_transportation]
