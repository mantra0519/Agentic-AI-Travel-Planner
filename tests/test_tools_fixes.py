from datetime import date
from unittest.mock import MagicMock, patch

from travel_planner.tools.places import PlaceSearch
from travel_planner.tools.weather import WeatherForecastTool, summarise_daily

GET = "travel_planner.tools.weather.requests.get"


def _slot(stamp: str, low: float, high: float, description: str) -> dict:
    return {
        "dt_txt": stamp,
        "main": {"temp_min": low, "temp_max": high, "temp": (low + high) / 2},
        "weather": [{"description": description}],
    }


def test_weather_requests_use_metric_units() -> None:
    response = MagicMock(status_code=200)
    response.json.return_value = {"main": {"temp": 14.2}}
    with patch(GET, return_value=response) as mock_get:
        WeatherForecastTool("key").get_current_weather("Lisbon")
        WeatherForecastTool("key").get_forecast_weather("Lisbon")
    for call in mock_get.call_args_list:
        assert call.kwargs["params"]["units"] == "metric"
    assert mock_get.call_args_list[1].kwargs["params"]["cnt"] == 40


def test_forecast_is_summarised_per_day() -> None:
    forecast = {
        "list": [
            _slot("2026-12-02 09:00:00", 8, 11, "light rain"),
            _slot("2026-12-02 12:00:00", 10, 14, "light rain"),
            _slot("2026-12-02 15:00:00", 11, 13, "broken clouds"),
            _slot("2026-12-03 09:00:00", 7, 12, "clear sky"),
        ]
    }
    days = summarise_daily(forecast)
    assert [(d.day, d.temp_min_c, d.temp_max_c, d.summary) for d in days] == [
        (date(2026, 12, 2), 8, 14, "light rain"),
        (date(2026, 12, 3), 7, 12, "clear sky"),
    ]


def test_empty_forecast_gives_no_days() -> None:
    assert summarise_daily({}) == []


def test_web_search_uses_tavily_answer() -> None:
    with patch("travel_planner.tools.places.tavily_answer", return_value="Alfama"):
        result = PlaceSearch().search("attractions in Lisbon")
    assert (result.provider, result.text) == ("tavily", "Alfama")
