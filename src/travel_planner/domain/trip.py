from datetime import date, timedelta
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field, model_validator

from travel_planner.domain.money import CurrencyCode, Money

MAX_TRIP_DAYS = 14


class Constraint(StrEnum):
    VEGETARIAN = "vegetarian"
    VEGAN = "vegan"
    GLUTEN_FREE = "gluten_free"
    HALAL = "halal"
    WHEELCHAIR = "wheelchair_accessible"
    NO_FLIGHTS = "no_flights"
    NO_CAR = "no_car"


class Travellers(BaseModel):
    adults: int = Field(default=1, ge=1, le=20)
    children: int = Field(default=0, ge=0, le=20)

    @property
    def total(self) -> int:
        return self.adults + self.children


class TripRequest(BaseModel):
    destination: str = Field(min_length=2, max_length=100)
    origin: str | None = Field(default=None, max_length=100)
    start_date: date | None = None
    end_date: date | None = None
    num_days: int | None = Field(default=None, ge=1, le=MAX_TRIP_DAYS)
    travellers: Travellers = Field(default_factory=Travellers)
    budget: Money | None = None
    interests: list[str] = Field(default_factory=list, max_length=10)
    constraints: list[Constraint] = Field(default_factory=list)
    notes: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def check_duration(self) -> Self:
        if self.end_date and not self.start_date:
            raise ValueError("end_date requires start_date")
        if self.start_date and self.end_date:
            if self.end_date < self.start_date:
                raise ValueError("end_date is before start_date")
            span = (self.end_date - self.start_date).days + 1
            if self.num_days is not None and self.num_days != span:
                raise ValueError(f"num_days={self.num_days} but the dates span {span} days")
            if span > MAX_TRIP_DAYS:
                raise ValueError(f"trips longer than {MAX_TRIP_DAYS} days are not supported")
            self.num_days = span
        if self.num_days is None:
            raise ValueError("give either dates or num_days")
        return self

    @property
    def day_count(self) -> int:
        assert self.num_days is not None
        return self.num_days

    @property
    def currency(self) -> CurrencyCode | None:
        return self.budget.currency if self.budget else None

    def date_of(self, day_number: int) -> date | None:
        if self.start_date is None:
            return None
        return self.start_date + timedelta(days=day_number - 1)
