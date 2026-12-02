import traceback
from unittest.mock import patch

import pytest
import requests

from utils.weather_info import WeatherForecastTool

SECRET_KEY = "super-secret-appid-value"


def _formatted_traceback(exc: BaseException) -> str:
    """What a real `logger.exception(...)` call would actually print."""
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def test_current_weather_network_error_does_not_leak_api_key():
    tool = WeatherForecastTool(api_key=SECRET_KEY)
    leaking_error = requests.exceptions.ConnectionError(
        f"Failed to connect: https://api.openweathermap.org/data/2.5/weather?q=Paris&appid={SECRET_KEY}"
    )
    with (
        patch("utils.weather_info.requests.get", side_effect=leaking_error),
        pytest.raises(RuntimeError) as exc_info,
    ):
        tool.get_current_weather("Paris")

    assert SECRET_KEY not in str(exc_info.value)
    assert SECRET_KEY not in _formatted_traceback(exc_info.value)


def test_forecast_weather_network_error_does_not_leak_api_key():
    tool = WeatherForecastTool(api_key=SECRET_KEY)
    leaking_error = requests.exceptions.ConnectionError(
        f"Failed to connect: https://api.openweathermap.org/data/2.5/forecast?q=Paris&appid={SECRET_KEY}"
    )
    with (
        patch("utils.weather_info.requests.get", side_effect=leaking_error),
        pytest.raises(RuntimeError) as exc_info,
    ):
        tool.get_forecast_weather("Paris")

    assert SECRET_KEY not in str(exc_info.value)
    assert SECRET_KEY not in _formatted_traceback(exc_info.value)
