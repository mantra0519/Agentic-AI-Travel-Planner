from unittest.mock import MagicMock, patch

import pytest

from travel_planner.tools.currency import CurrencyConverter


def _mock_response(rate: float):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = [{"rate": rate}]
    return mock_resp


def test_convert_same_currency_skips_request():
    converter = CurrencyConverter()
    with patch("travel_planner.tools.currency.requests.get") as mock_get:
        result = converter.convert(100, "USD", "usd")
    mock_get.assert_not_called()
    assert result == 100


def test_convert_calls_api_and_rounds():
    converter = CurrencyConverter()
    with patch(
        "travel_planner.tools.currency.requests.get", return_value=_mock_response(1.2345)
    ) as mock_get:
        result = converter.convert(100, "USD", "EUR")
    mock_get.assert_called_once()
    assert result == 123.45


def test_convert_raises_on_empty_rates():
    converter = CurrencyConverter()
    empty_resp = MagicMock()
    empty_resp.status_code = 200
    empty_resp.raise_for_status = MagicMock()
    empty_resp.json.return_value = []
    with (
        patch("travel_planner.tools.currency.requests.get", return_value=empty_resp),
        pytest.raises(ValueError, match="No exchange rate found"),
    ):
        converter.convert(100, "USD", "XYZ")
