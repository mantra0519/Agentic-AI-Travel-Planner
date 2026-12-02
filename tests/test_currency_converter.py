from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from travel_planner.domain.pricing import MissingRateError
from travel_planner.tools.currency import CurrencyConverter, fetch_rates

GET = "travel_planner.tools.currency.requests.get"


def _response(rows: list[dict]) -> MagicMock:
    response = MagicMock(status_code=200)
    response.json.return_value = rows
    return response


def _row(quote: str, rate: float, base: str = "USD") -> dict:
    return {"date": "2026-12-02", "base": base, "quote": quote, "rate": rate}


def test_convert_same_currency_skips_request() -> None:
    with patch(GET) as mock_get:
        result = CurrencyConverter().convert(100, "USD", "usd")
    mock_get.assert_not_called()
    assert result == 100


def test_convert_calls_api_and_rounds() -> None:
    with patch(GET, return_value=_response([_row("EUR", 1.2345)])) as mock_get:
        result = CurrencyConverter().convert(100, "USD", "EUR")
    mock_get.assert_called_once()
    assert result == 123.45


def test_convert_raises_on_empty_rates() -> None:
    with (
        patch(GET, return_value=_response([])),
        pytest.raises(ValueError, match="No exchange rate found"),
    ):
        CurrencyConverter().convert(100, "USD", "XYZ")


def test_fetch_rates_builds_table_with_decimal_rates_and_date() -> None:
    rows = [_row("EUR", 0.92, "CAD"), _row("JPY", 108.5, "CAD")]
    with patch(GET, return_value=_response(rows)) as mock_get:
        table = fetch_rates("cad", {"EUR", "JPY", "CAD"})
    assert mock_get.call_args.kwargs["params"] == {"base": "CAD", "quotes": "EUR,JPY"}
    assert table.rates == {"EUR": Decimal("0.92"), "JPY": Decimal("108.5")}
    assert table.as_of.isoformat() == "2026-12-02"


def test_fetch_rates_with_only_base_currency_makes_no_request() -> None:
    with patch(GET) as mock_get:
        table = fetch_rates("EUR", {"eur"})
    mock_get.assert_not_called()
    assert table.rates == {}


def test_fetch_rates_reports_missing_currency() -> None:
    with (
        patch(GET, return_value=_response([_row("EUR", 0.9)])),
        pytest.raises(MissingRateError, match="XAU"),
    ):
        fetch_rates("USD", {"EUR", "XAU"})
