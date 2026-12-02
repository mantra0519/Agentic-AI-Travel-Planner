from datetime import date
from decimal import Decimal

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from travel_planner.domain.money import normalise_currency
from travel_planner.domain.pricing import MissingRateError, RateTable

FRANKFURTER_RATES_URL = "https://api.frankfurter.dev/v2/rates"

_retry_on_network_error = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
)


@_retry_on_network_error
def _get_rates(base: str, quotes: list[str]) -> list[dict]:
    response = requests.get(
        FRANKFURTER_RATES_URL, params={"base": base, "quotes": ",".join(quotes)}, timeout=10
    )
    response.raise_for_status()
    return response.json()


def fetch_rates(base: str, quotes: set[str]) -> RateTable:
    base = normalise_currency(base)
    wanted = sorted({normalise_currency(code) for code in quotes} - {base})
    if not wanted:
        return RateTable(base=base)
    rows = _get_rates(base, wanted)
    rates = {row["quote"]: Decimal(str(row["rate"])) for row in rows}
    missing = set(wanted) - set(rates)
    if missing:
        raise MissingRateError(f"Frankfurter has no {base} rate for {sorted(missing)}")
    as_of = min(date.fromisoformat(row["date"]) for row in rows)
    return RateTable(base=base, rates=rates, as_of=as_of)


class CurrencyConverter:
    def convert(self, amount: float, from_currency: str, to_currency: str) -> float:
        source, target = normalise_currency(from_currency), normalise_currency(to_currency)
        if source == target:
            return amount
        try:
            rates = fetch_rates(source, {target})
        except MissingRateError as exc:
            raise ValueError(f"No exchange rate found for {source}/{target}.") from exc
        return float(round(Decimal(str(amount)) * rates.rate(target), 2))
