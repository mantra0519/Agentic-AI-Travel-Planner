from datetime import time
from decimal import Decimal

from travel_planner.agents.checks import deterministic_issues
from travel_planner.domain.itinerary import Category, DayDraft, ItemDraft, ItineraryDraft
from travel_planner.domain.money import Money
from travel_planner.domain.pricing import RateTable, price_itinerary
from travel_planner.domain.trip import TripRequest

RATES = RateTable(base="EUR")


def build(
    items: list[ItemDraft], constraints: list[str] | None = None, budget: str = "100", days: int = 1
):
    request = TripRequest(
        destination="Lisbon",
        num_days=days,
        budget={"amount": budget, "currency": "EUR"},
        constraints=constraints or [],
    )
    draft = ItineraryDraft(destination="Lisbon", days=[DayDraft(day_number=1, items=items)])
    return price_itinerary(draft, request, RATES)


def entry(
    place: str,
    category: Category = Category.SIGHT,
    amount: str = "10",
    sources=("S1",),
    hour: int = 10,
    description: str = "",
) -> ItemDraft:
    return ItemDraft(
        start_time=time(hour),
        place=place,
        category=category,
        description=description,
        cost=Money(amount=Decimal(amount), currency="EUR"),
        source_ids=list(sources),
    )


EVIDENCE = {
    "S1": "Castelo de Sao Jorge, Cervejaria Ramiro, Gelato Davvero, Lisbon to Porto flight, "
    "Fish market tour, Jerónimos Monastery, Kyoto Hostel Hub"
}


def codes(itinerary, evidence: dict[str, str] | None = None, tolerance: float = 0.05) -> list[str]:
    found = deterministic_issues(itinerary, evidence or EVIDENCE, tolerance)
    return [issue.code for issue in found]


def test_clean_plan_has_no_issues() -> None:
    assert codes(build([entry("Castelo")])) == []


def test_budget_tolerance_allows_five_percent() -> None:
    assert codes(build([entry("Castelo", amount="105")])) == []
    assert codes(build([entry("Castelo", amount="105.01")])) == ["over_budget"]


def test_day_count_mismatch() -> None:
    assert codes(build([entry("Castelo")], days=2)) == ["day_count", "no_lodging"]


def test_ungrounded_and_unknown_sources() -> None:
    assert codes(build([entry("Castelo", sources=())])) == ["ungrounded"]
    assert codes(build([entry("Castelo", sources=("S7",))])) == ["ungrounded"]


def test_vegetarian_constraint_flags_meat() -> None:
    itinerary = build(
        [entry("Cervejaria Ramiro", Category.FOOD, description="seafood platter")],
        constraints=["vegetarian"],
    )
    assert codes(itinerary) == ["constraint"]


def test_meat_words_outside_food_are_ignored() -> None:
    itinerary = build([entry("Fish market tour", Category.SIGHT)], constraints=["vegetarian"])
    assert codes(itinerary) == []


def test_vegan_also_flags_dairy() -> None:
    itinerary = build([entry("Gelato Davvero", Category.FOOD)], constraints=["vegan"])
    assert codes(itinerary) == ["constraint"]


def test_no_flights_constraint() -> None:
    itinerary = build(
        [entry("Lisbon to Porto flight", Category.TRANSPORT)], constraints=["no_flights"]
    )
    assert codes(itinerary) == ["constraint"]


def test_very_early_sightseeing_is_flagged() -> None:
    assert codes(build([entry("Castelo", hour=4)])) == ["time"]


def test_leaked_tool_syntax_is_flagged() -> None:
    itinerary = build([entry('<function=search_places>{"place": "Lisbon"}</function>')])
    assert "leaked_tool_syntax" in codes(itinerary)


def test_place_must_be_mentioned_in_cited_evidence() -> None:
    assert codes(build([entry("Oceanario de Lisboa")])) == ["ungrounded"]


def test_accents_and_case_are_ignored_when_matching() -> None:
    assert codes(build([entry("JERONIMOS monastery")])) == []


def test_generic_place_names_cannot_be_verified() -> None:
    assert codes(build([entry("Local restaurant in Lisbon", Category.FOOD)])) == ["ungrounded"]


def test_multi_day_trip_needs_lodging() -> None:
    two_days = build([entry("Castelo")], days=2)
    assert "no_lodging" in codes(two_days)


def test_full_name_match_accepts_names_made_of_short_or_generic_words() -> None:
    itinerary = build([entry("Kyoto Hostel Hub", Category.LODGING)])
    assert codes(itinerary) == []


def test_same_place_on_two_days_is_flagged_but_lodging_is_not() -> None:
    request = TripRequest(
        destination="Lisbon", num_days=2, budget={"amount": "100", "currency": "EUR"}
    )
    days = [
        DayDraft(
            day_number=1, items=[entry("Castelo"), entry("Hotel Lisboa Plaza", Category.LODGING)]
        ),
        DayDraft(
            day_number=2,
            items=[entry("Castelo", hour=11), entry("Hotel Lisboa Plaza", Category.LODGING)],
        ),
    ]
    itinerary = price_itinerary(ItineraryDraft(destination="Lisbon", days=days), request, RATES)
    evidence = {"S1": "Castelo, Hotel Lisboa Plaza"}
    found = deterministic_issues(itinerary, evidence, 0.05)
    assert [issue.code for issue in found] == ["repeated_place"]
    assert "castelo" in found[0].message


def test_transport_needs_a_valid_source_but_no_name_match() -> None:
    assert codes(build([entry("Bus transport", Category.TRANSPORT)])) == []
    assert codes(build([entry("Bus transport", Category.TRANSPORT, sources=("S9",))])) == [
        "ungrounded"
    ]


def test_place_cited_to_the_wrong_source_is_a_soft_miscitation() -> None:
    evidence = {"S1": "Castelo de Sao Jorge", "S2": "Gwangjang Market street food"}
    itinerary = build([entry("Gwangjang Market", Category.FOOD, sources=("S1",))])
    found = deterministic_issues(itinerary, evidence, 0.05)
    assert [(issue.code, issue.severity) for issue in found] == [("miscited", "soft")]
    assert "S2" in found[0].message


def test_place_missing_from_all_evidence_is_still_hard() -> None:
    itinerary = build([entry("Oceanario de Lisboa")])
    assert [issue.severity for issue in deterministic_issues(itinerary, EVIDENCE, 0.05)] == ["hard"]


def test_repeated_meals_and_transport_are_allowed() -> None:
    request = TripRequest(
        destination="Lisbon", num_days=2, budget={"amount": "100", "currency": "EUR"}
    )
    days = [
        DayDraft(
            day_number=n,
            items=[
                entry("Cervejaria Ramiro", Category.FOOD, amount="5"),
                entry("Metro", Category.TRANSPORT, amount="2"),
            ],
        )
        for n in (1, 2)
    ]
    itinerary = price_itinerary(ItineraryDraft(destination="Lisbon", days=days), request, RATES)
    found = deterministic_issues(itinerary, {"S1": "Cervejaria Ramiro, Metro"}, 0.05)
    assert "repeated_place" not in [issue.code for issue in found]
