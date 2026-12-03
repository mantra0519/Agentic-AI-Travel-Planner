from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import date
from typing import Any

import requests
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5"
FORECAST_SLOTS = 40

_retry_on_network_error = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
)


class DailyForecast(BaseModel):
    day: date
    temp_min_c: float
    temp_max_c: float
    summary: str


def most_common(values: Iterable[str]) -> str:
    return Counter(values).most_common(1)[0][0]


def summarise_daily(forecast: dict[str, Any]) -> list[DailyForecast]:
    slots: dict[date, list[dict[str, Any]]] = defaultdict(list)
    for slot in forecast.get("list", []):
        slots[date.fromisoformat(slot["dt_txt"][:10])].append(slot)
    return [
        DailyForecast(
            day=day,
            temp_min_c=min(slot["main"]["temp_min"] for slot in day_slots),
            temp_max_c=max(slot["main"]["temp_max"] for slot in day_slots),
            summary=most_common(slot["weather"][0]["description"] for slot in day_slots),
        )
        for day, day_slots in sorted(slots.items())
    ]


class WeatherForecastTool:
    def __init__(self, api_key: str | None) -> None:
        self.api_key = api_key

    def get_current_weather(self, place: str) -> dict[str, Any]:
        try:
            return self._get("weather", place)
        except requests.exceptions.RequestException:
            raise RuntimeError(f"Weather lookup failed for '{place}' (network error).") from None

    def get_forecast_weather(self, place: str) -> dict[str, Any]:
        try:
            return self._get("forecast", place, cnt=FORECAST_SLOTS)
        except requests.exceptions.RequestException:
            raise RuntimeError(
                f"Weather forecast lookup failed for '{place}' (network error)."
            ) from None

    def get_daily_forecast(self, place: str) -> list[DailyForecast]:
        return summarise_daily(self.get_forecast_weather(place))

    @_retry_on_network_error
    def _get(self, endpoint: str, place: str, **extra: Any) -> dict[str, Any]:
        params = {"q": place, "appid": self.api_key, "units": "metric", **extra}
        response = requests.get(f"{OPENWEATHER_URL}/{endpoint}", params=params, timeout=10)
        return response.json() if response.status_code == 200 else {}
