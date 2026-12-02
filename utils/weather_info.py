from typing import Any

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

_retry_on_network_error = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
)


class WeatherForecastTool:
    def __init__(self, api_key: str | None) -> None:
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5"

    def get_current_weather(self, place: str) -> dict[str, Any]:
        try:
            return self._get_current_weather(place)
        except requests.exceptions.RequestException:
            raise RuntimeError(f"Weather lookup failed for '{place}' (network error).") from None

    @_retry_on_network_error
    def _get_current_weather(self, place: str) -> dict[str, Any]:
        params = {"q": place, "appid": self.api_key}
        response = requests.get(f"{self.base_url}/weather", params=params, timeout=10)
        return response.json() if response.status_code == 200 else {}

    def get_forecast_weather(self, place: str) -> dict[str, Any]:
        try:
            return self._get_forecast_weather(place)
        except requests.exceptions.RequestException:
            raise RuntimeError(
                f"Weather forecast lookup failed for '{place}' (network error)."
            ) from None

    @_retry_on_network_error
    def _get_forecast_weather(self, place: str) -> dict[str, Any]:
        params = {"q": place, "appid": self.api_key, "cnt": 10, "units": "metric"}
        response = requests.get(f"{self.base_url}/forecast", params=params, timeout=10)
        return response.json() if response.status_code == 200 else {}
