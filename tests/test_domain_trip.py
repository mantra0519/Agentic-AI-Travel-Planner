from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from travel_planner.domain.money import Money
from travel_planner.domain.trip import Constraint, TripRequest


def test_dates_set_day_count() -> None:
    trip = TripRequest(destination="Lisbon", start_date=date(2027, 3, 1), end_date=date(2027, 3, 3))
    assert trip.day_count == 3
    assert trip.date_of(3) == date(2027, 3, 3)


def test_num_days_without_dates() -> None:
    trip = TripRequest(destination="Kyoto", num_days=5)
    assert trip.day_count == 5
    assert trip.date_of(1) is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "either dates or num_days"),
        ({"start_date": date(2027, 3, 3), "end_date": date(2027, 3, 1)}, "before start_date"),
        ({"end_date": date(2027, 3, 1), "num_days": 2}, "requires start_date"),
        (
            {"start_date": date(2027, 3, 1), "end_date": date(2027, 3, 3), "num_days": 5},
            "span 3 days",
        ),
        ({"start_date": date(2027, 3, 1), "end_date": date(2027, 3, 20)}, "longer than 14"),
        ({"num_days": 0}, "greater than or equal to 1"),
    ],
)
def test_invalid_durations_are_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        TripRequest(destination="Paris", **kwargs)


def test_budget_currency_is_normalised() -> None:
    trip = TripRequest(
        destination="Reykjavik", num_days=4, budget={"amount": 2000, "currency": "usd"}
    )
    assert trip.currency == "USD"
    assert trip.budget == Money(amount=Decimal("2000.00"), currency="USD")


@pytest.mark.parametrize("code", ["US", "EURO", "12A", ""])
def test_invalid_currency_codes_are_rejected(code: str) -> None:
    with pytest.raises(ValidationError, match="ISO 4217"):
        Money(amount=10, currency=code)


def test_money_rounds_half_even_to_cents() -> None:
    assert Money(amount=Decimal("10.125"), currency="EUR").amount == Decimal("10.12")
    assert Money(amount=Decimal("10.135"), currency="EUR").amount == Decimal("10.14")


def test_negative_money_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Money(amount=-1, currency="EUR")


def test_constraints_parse_from_strings() -> None:
    trip = TripRequest(
        destination="Montreal", num_days=2, constraints=["no_flights", "wheelchair_accessible"]
    )
    assert trip.constraints == [Constraint.NO_FLIGHTS, Constraint.WHEELCHAIR]
    assert trip.travellers.total == 1
