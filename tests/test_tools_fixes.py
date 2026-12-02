from datetime import date
from unittest.mock import MagicMock, patch

import pytest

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


def _search_with(google_result: object) -> tuple[PlaceSearch, MagicMock]:
    search = PlaceSearch(None)
    search.google = MagicMock()
    if isinstance(google_result, Exception):
        search.google.run.side_effect = google_result
    else:
        search.google.run.return_value = google_result
    return search, MagicMock(return_value="Belem Tower")


@pytest.mark.parametrize(
    "google_result",
    ["", "Google Places did not find any places that match the description", RuntimeError("quota")],
)
def test_empty_or_failing_google_falls_back_to_web_search(google_result: object) -> None:
    search, tavily = _search_with(google_result)
    with patch("travel_planner.tools.places.tavily_answer", tavily):
        result = search.search("attractions in Lisbon")
    assert result.provider == "tavily"
    assert result.text == "Belem Tower"


def test_google_result_is_used_when_present() -> None:
    search, tavily = _search_with("1. Castelo de Sao Jorge")
    with patch("travel_planner.tools.places.tavily_answer", tavily):
        result = search.search("attractions in Lisbon")
    assert result.provider == "google_places"
    tavily.assert_not_called()


def test_without_google_key_only_web_search_is_used() -> None:
    with patch("travel_planner.tools.places.tavily_answer", return_value="Alfama"):
        result = PlaceSearch(None).search("attractions in Lisbon")
    assert (result.provider, result.text) == ("tavily", "Alfama")
