from decimal import ROUND_HALF_EVEN, Decimal
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

CENT = Decimal("0.01")


def normalise_currency(code: str) -> str:
    cleaned = code.strip().upper()
    if len(cleaned) != 3 or not cleaned.isalpha():
        raise ValueError(f"not an ISO 4217 currency code: {code!r}")
    return cleaned


CurrencyCode = Annotated[str, AfterValidator(normalise_currency)]


def round_money(amount: Decimal) -> Decimal:
    return amount.quantize(CENT, rounding=ROUND_HALF_EVEN)


class Money(BaseModel):
    model_config = ConfigDict(frozen=True)

    amount: Decimal = Field(ge=0, le=Decimal(10_000_000))
    currency: CurrencyCode

    @field_validator("amount")
    @classmethod
    def round_to_cents(cls, amount: Decimal) -> Decimal:
        return round_money(amount)
