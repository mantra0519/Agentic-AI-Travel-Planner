import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

_retry_on_network_error = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
)


class WeatherForecastTool:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5"

    def get_current_weather(self, place: str):
        """Get current weather of a place"""
        try:
            return self._get_current_weather(place)
        except requests.exceptions.RequestException:
            # The API key is sent as a URL query param, so a raw network exception's
            # string representation can embed it (e.g. in the failed request URL).
            # Never let that reach the model/user - raise a clean message instead.
            raise RuntimeError(f"Weather lookup failed for '{place}' (network error).") from None

    @_retry_on_network_error
    def _get_current_weather(self, place: str):
        url = f"{self.base_url}/weather"
        params = {
            "q": place,
            "appid": self.api_key,
        }
        response = requests.get(url, params=params, timeout=10)
        return response.json() if response.status_code == 200 else {}

    def get_forecast_weather(self, place: str):
        """Get weather forecast of a place"""
        try:
            return self._get_forecast_weather(place)
        except requests.exceptions.RequestException:
            raise RuntimeError(f"Weather forecast lookup failed for '{place}' (network error).") from None

    @_retry_on_network_error
    def _get_forecast_weather(self, place: str):
        url = f"{self.base_url}/forecast"
        params = {
            "q": place,
            "appid": self.api_key,
            "cnt": 10,
            "units": "metric"
        }
        response = requests.get(url, params=params, timeout=10)
        return response.json() if response.status_code == 200 else {}
