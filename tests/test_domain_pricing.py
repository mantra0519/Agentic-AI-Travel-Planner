from datetime import date, time
from decimal import Decimal

import pytest
from pydantic import ValidationError

from travel_planner.domain.itinerary import Category, DayDraft, ItemDraft, ItineraryDraft
from travel_planner.domain.money import Money
from travel_planner.domain.pricing import MissingRateError, RateTable, price_itinerary
from travel_planner.domain.trip import TripRequest

RATES = RateTable(
    base="EUR", rates={"USD": Decimal("1.10"), "JPY": Decimal("160")}, as_of=date(2026, 12, 2)
)


def item(
    hour: int, place: str, category: Category, amount: str | None, currency: str = "EUR"
) -> ItemDraft:
    cost = None if amount is None else Money(amount=Decimal(amount), currency=currency)
    return ItemDraft(start_time=time(hour), place=place, category=category, cost=cost)


def draft(*days: list[ItemDraft]) -> ItineraryDraft:
    return ItineraryDraft(
        destination="Lisbon",
        days=[DayDraft(day_number=index, items=items) for index, items in enumerate(days, start=1)],
    )


def trip(budget: str | None = "1000", currency: str = "EUR", adults: int = 2) -> TripRequest:
    return TripRequest(
        destination="Lisbon",
        start_date=date(2027, 3, 1),
        num_days=2,
        travellers={"adults": adults},
        budget=None if budget is None else {"amount": budget, "currency": currency},
    )


def test_totals_are_sums_of_item_lines() -> None:
    plan = draft(
        [item(9, "Jeronimos", Category.SIGHT, "20"), item(13, "Ramiro", Category.FOOD, "60.50")],
        [item(10, "Tram 28", Category.TRANSPORT, "6"), item(20, "Fado", Category.ACTIVITY, None)],
    )
    priced = price_itinerary(plan, trip(), RATES)

    assert [day.total for day in priced.days] == [Decimal("80.50"), Decimal("6")]
    assert priced.budget.total == Decimal("86.50")
    assert priced.budget.per_person == Decimal("43.25")
    assert priced.budget.by_category == {
        Category.SIGHT: Decimal("20"),
        Category.FOOD: Decimal("60.50"),
        Category.TRANSPORT: Decimal("6"),
    }
    assert priced.budget.unpriced_items == 1
    assert priced.budget.remaining == Decimal("913.50")
    assert priced.budget.status == "within"
    assert priced.days[1].date == date(2027, 3, 2)


def test_costs_are_converted_into_trip_currency_and_rounded_per_line() -> None:
    plan = draft(
        [
            item(9, "Museum", Category.SIGHT, "10", "USD"),
            item(12, "Lunch", Category.FOOD, "1000", "JPY"),
        ]
    )
    priced = price_itinerary(plan, trip(budget="5", currency="EUR"), RATES)

    lines = [entry.cost_in_trip_currency for entry in priced.days[0].items]
    assert lines == [Decimal("9.09"), Decimal("6.25")]
    assert priced.budget.total == sum(lines)
    assert priced.budget.status == "over"
    assert priced.budget.remaining == Decimal("-10.34")


def test_cross_rate_conversion_goes_through_the_base() -> None:
    plan = draft([item(9, "Temple", Category.SIGHT, "1600", "JPY")])
    priced = price_itinerary(plan, trip(budget="100", currency="USD"), RATES)
    assert priced.days[0].items[0].cost_in_trip_currency == Decimal("11.00")


def test_missing_rate_raises() -> None:
    plan = draft([item(9, "Market", Category.FOOD, "50", "GBP")])
    with pytest.raises(MissingRateError, match="GBP"):
        price_itinerary(plan, trip(), RATES)


def test_no_budget_uses_default_currency() -> None:
    plan = draft([item(9, "Museum", Category.SIGHT, "11", "USD")])
    priced = price_itinerary(plan, trip(budget=None), RATES, default_currency="USD")
    assert priced.budget.currency == "USD"
    assert priced.budget.status == "no_budget"
    assert priced.budget.remaining is None


def test_items_are_sorted_by_start_time() -> None:
    day = DayDraft(
        day_number=1,
        items=[item(15, "B", Category.SIGHT, None), item(9, "A", Category.SIGHT, None)],
    )
    assert [entry.place for entry in day.items] == ["A", "B"]


def test_day_numbers_must_be_consecutive() -> None:
    with pytest.raises(ValidationError, match="day numbers"):
        ItineraryDraft(
            destination="Lisbon",
            days=[
                DayDraft(day_number=1, items=[item(9, "A", Category.SIGHT, None)]),
                DayDraft(day_number=3, items=[item(9, "B", Category.SIGHT, None)]),
            ],
        )
