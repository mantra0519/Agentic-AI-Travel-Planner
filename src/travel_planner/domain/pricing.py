from collections.abc import Iterable
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field

from travel_planner.domain.itinerary import (
    Budget,
    BudgetStatus,
    Category,
    Day,
    DayDraft,
    Item,
    ItemDraft,
    Itinerary,
    ItineraryDraft,
)
from travel_planner.domain.money import CurrencyCode, Money, round_money
from travel_planner.domain.trip import TripRequest


class MissingRateError(ValueError):
    pass


class RateTable(BaseModel):
    base: CurrencyCode
    rates: dict[CurrencyCode, Decimal] = Field(default_factory=dict)
    as_of: date | None = None

    def rate(self, currency: str) -> Decimal:
        if currency == self.base:
            return Decimal(1)
        if currency not in self.rates:
            raise MissingRateError(f"no exchange rate for {self.base}->{currency}")
        return self.rates[currency]

    def convert(self, money: Money, to: str) -> Decimal:
        if money.currency == to:
            return money.amount
        return money.amount / self.rate(money.currency) * self.rate(to)


def currencies_in(draft: ItineraryDraft) -> set[str]:
    return {item.cost.currency for day in draft.days for item in day.items if item.cost}


def price_item(draft: ItemDraft, rates: RateTable, currency: str) -> Item:
    converted = None if draft.cost is None else round_money(rates.convert(draft.cost, currency))
    return Item(**dict(draft), cost_in_trip_currency=converted)


def price_day(day: DayDraft, request: TripRequest, rates: RateTable, currency: str) -> Day:
    items = [price_item(item, rates, currency) for item in day.items]
    total = sum((item.cost_in_trip_currency or Decimal(0) for item in items), Decimal(0))
    return Day(
        day_number=day.day_number,
        date=request.date_of(day.day_number),
        items=items,
        total=total,
    )


def budget_status(total: Decimal, limit: Decimal | None) -> BudgetStatus:
    if limit is None:
        return "no_budget"
    return "within" if total <= limit else "over"


def summarise_budget(days: Iterable[Day], request: TripRequest, currency: str) -> Budget:
    items = [item for day in days for item in day.items]
    by_category = {category: Decimal(0) for category in Category}
    for item in items:
        if item.cost_in_trip_currency is not None:
            by_category[item.category] += item.cost_in_trip_currency
    total = sum(by_category.values(), Decimal(0))
    limit = request.budget.amount if request.budget else None
    return Budget(
        currency=currency,
        total=total,
        per_person=round_money(total / request.travellers.total),
        by_category={category: amount for category, amount in by_category.items() if amount},
        limit=limit,
        remaining=None if limit is None else limit - total,
        status=budget_status(total, limit),
        unpriced_items=sum(1 for item in items if item.cost is None),
    )


def price_itinerary(
    draft: ItineraryDraft, request: TripRequest, rates: RateTable, default_currency: str = "USD"
) -> Itinerary:
    currency = request.currency or default_currency
    days = [price_day(day, request, rates, currency) for day in draft.days]
    return Itinerary(
        request=request,
        destination=draft.destination,
        days=days,
        budget=summarise_budget(days, request, currency),
        assumptions=draft.assumptions,
        sources=draft.sources,
        rates_as_of=rates.as_of,
    )
