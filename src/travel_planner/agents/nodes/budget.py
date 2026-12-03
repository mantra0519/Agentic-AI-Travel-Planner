from collections.abc import Callable

import requests

from travel_planner.agents.state import Issue, PlanState, Step
from travel_planner.domain.pricing import (
    MissingRateError,
    RateTable,
    currencies_in,
    price_itinerary,
)

RateFetcher = Callable[[str, set[str]], RateTable]


def make_budget(fetch_rates: RateFetcher, default_currency: str) -> Callable:
    def budget(state: PlanState) -> PlanState:
        draft = state.get("draft")
        if draft is None:
            return {"steps": [Step(node="budget", note="no draft to price")]}
        request = state["request"]
        currency = request.currency or default_currency
        try:
            rates = fetch_rates(currency, currencies_in(draft))
        except (MissingRateError, requests.exceptions.RequestException) as exc:
            issue = Issue(
                code="unpriceable",
                message=f"Could not convert costs into {currency}: {exc}. "
                f"Give costs in {currency} or a major currency.",
            )
            return {
                "issues": [*state["issues"], issue],
                "steps": [Step(node="budget", note=str(exc))],
            }
        itinerary = price_itinerary(draft, request, rates, default_currency)
        return {
            "itinerary": itinerary,
            "steps": [Step(node="budget", tool_calls=["fetch_rates"])],
        }

    return budget
