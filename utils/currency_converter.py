import requests


class CurrencyConverter:
    def __init__(self):
        self.base_url = "https://api.frankfurter.dev/v2/rates"

    def convert(self, amount: float, from_currency: str, to_currency: str) -> float:
        """Convert an amount using Frankfurter's latest reference rate."""
        from_currency = from_currency.strip().upper()
        to_currency = to_currency.strip().upper()

        if from_currency == to_currency:
            return amount

        response = requests.get(
            self.base_url,
            params={"base": from_currency, "quotes": to_currency},
            timeout=10,
        )
        response.raise_for_status()

        rates = response.json()
        if not rates:
            raise ValueError(
                f"No exchange rate found for {from_currency}/{to_currency}."
            )

        return round(amount * float(rates[0]["rate"]), 2)
