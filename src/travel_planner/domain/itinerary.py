from datetime import date, time
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, WithJsonSchema, field_validator, model_validator

from travel_planner.domain.money import CurrencyCode, Money
from travel_planner.domain.trip import TripRequest

ClockTime = Annotated[
    time,
    WithJsonSchema(
        {"type": "string", "pattern": r"^([01]\d|2[0-3]):[0-5]\d$", "description": "24-hour HH:MM"}
    ),
]


class SourceKind(StrEnum):
    TOOL = "tool"
    GUIDE = "guide"
    WEB = "web"


class Category(StrEnum):
    SIGHT = "sight"
    FOOD = "food"
    ACTIVITY = "activity"
    TRANSPORT = "transport"
    LODGING = "lodging"
    OTHER = "other"


class Source(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    kind: SourceKind
    title: str = Field(max_length=200)
    url: str | None = None


class ItemDraft(BaseModel):
    start_time: ClockTime
    place: str = Field(min_length=1, max_length=120)
    category: Category
    description: str = Field(default="", max_length=300)
    cost: Money | None = None
    source_ids: list[str] = Field(default_factory=list)


class DayDraft(BaseModel):
    day_number: int = Field(ge=1)
    items: list[ItemDraft] = Field(min_length=1, max_length=12)

    @field_validator("items")
    @classmethod
    def sort_by_time(cls, items: list[ItemDraft]) -> list[ItemDraft]:
        return sorted(items, key=lambda item: item.start_time)


class ItineraryDraft(BaseModel):
    destination: str
    days: list[DayDraft] = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_day_numbers(self) -> Self:
        numbers = [day.day_number for day in self.days]
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError(f"day numbers must be 1..{len(numbers)} in order, got {numbers}")
        return self


class Item(ItemDraft):
    cost_in_trip_currency: Decimal | None = None


class Day(BaseModel):
    day_number: int
    date: date | None
    items: list[Item]
    total: Decimal


BudgetStatus = Literal["within", "over", "no_budget"]


class Budget(BaseModel):
    currency: CurrencyCode
    total: Decimal
    per_person: Decimal
    by_category: dict[Category, Decimal]
    limit: Decimal | None
    remaining: Decimal | None
    status: BudgetStatus
    unpriced_items: int


class Itinerary(BaseModel):
    request: TripRequest
    destination: str
    days: list[Day]
    budget: Budget
    assumptions: list[str]
    sources: list[Source]
    rates_as_of: date | None
