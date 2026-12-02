import os

from dotenv import load_dotenv
from langchain_core.tools import BaseTool, tool

from travel_planner.core.cache import ttl_cache
from travel_planner.core.settings import get_settings
from travel_planner.tools.weather import DailyForecast, WeatherForecastTool


def format_forecast(city: str, days: list[DailyForecast]) -> str:
    lines = [
        f"{day.day}: {day.temp_min_c:.0f} to {day.temp_max_c:.0f} °C, {day.summary}" for day in days
    ]
    header = f"Weather forecast for {city} (next {len(days)} days only):"
    return "\n".join([header, *lines])


class WeatherInfoTool:
    def __init__(self) -> None:
        load_dotenv()
        self.api_key = os.environ.get("OPENWEATHERMAP_API_KEY")
        self.weather_service = WeatherForecastTool(self.api_key)
        self.cache_ttl = get_settings().cache_ttl_seconds
        self.weather_tool_list = self._setup_tools()

    def _setup_tools(self) -> list[BaseTool]:
        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def get_current_weather(city: str) -> str:
            """Get current weather for a city"""
            weather_data = self.weather_service.get_current_weather(city)
            if not weather_data:
                return f"Could not fetch weather for {city}"
            temp = weather_data.get("main", {}).get("temp", "N/A")
            desc = weather_data.get("weather", [{}])[0].get("description", "N/A")
            return f"Current weather in {city}: {temp}°C, {desc}"

        @tool
        @ttl_cache(ttl=self.cache_ttl)
        def get_weather_forecast(city: str) -> str:
            """Get weather forecast for a city"""
            days = self.weather_service.get_daily_forecast(city)
            if days:
                return format_forecast(city, days)
            return f"Could not fetch forecast for {city}"

        return [get_current_weather, get_weather_forecast]
