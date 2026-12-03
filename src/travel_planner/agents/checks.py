import re
import unicodedata
from collections.abc import Iterable
from datetime import time
from decimal import Decimal

from travel_planner.agents.state import Issue
from travel_planner.domain.itinerary import Category, Item, Itinerary
from travel_planner.domain.trip import Constraint, TripRequest

LEAKED_TOOL_SYNTAX = re.compile(r"<function=|</function>|\"tool_calls\"|\bfunctions\.\w+\(")
MEAT_WORDS = re.compile(
    r"\b(steak|beef|pork|chicken|lamb|bacon|ham|sausage|seafood|fish|prawns?|shrimp|sushi|"
    r"bbq|barbecue|churrasco)\b",
    re.IGNORECASE,
)
ANIMAL_WORDS = re.compile(r"\b(cheese|dairy|egg|eggs|honey|butter|cream|gelato)\b", re.IGNORECASE)
FLIGHT_WORDS = re.compile(r"\b(flight|fly|flying|airline|plane)\b", re.IGNORECASE)
EARLIEST_VISIT = time(6, 0)
WORD = re.compile(r"[a-z0-9]+")
GENERIC_PLACE_WORDS = frozenset(
    {
        "restaurant",
        "restaurants",
        "cafe",
        "cafes",
        "bistro",
        "bakery",
        "market",
        "district",
        "neighborhood",
        "neighbourhood",
        "hotel",
        "hostel",
        "guesthouse",
        "apartment",
        "local",
        "traditional",
        "central",
        "city",
        "centre",
        "center",
        "street",
        "square",
        "area",
        "town",
        "walk",
        "walking",
        "tour",
        "house",
        "dinner",
        "lunch",
        "breakfast",
        "riverside",
        "view",
        "near",
        "with",
        "from",
        "into",
        "visit",
        "stay",
        "night",
        "evening",
        "morning",
        "afternoon",
    }
)


def items_of(itinerary: Itinerary) -> Iterable[tuple[int, Item]]:
    for day in itinerary.days:
        for item in day.items:
            yield day.day_number, item


def item_text(item: Item) -> str:
    return f"{item.place} {item.description}"


def check_day_count(itinerary: Itinerary, request: TripRequest) -> list[Issue]:
    if len(itinerary.days) == request.day_count:
        return []
    message = f"The plan has {len(itinerary.days)} days but the trip is {request.day_count} days."
    return [Issue(code="day_count", message=message)]


def check_budget(itinerary: Itinerary, tolerance: float) -> list[Issue]:
    budget = itinerary.budget
    if budget.limit is None or budget.total <= budget.limit * (1 + Decimal(str(tolerance))):
        return []
    over = budget.total - budget.limit
    message = (
        f"Total {budget.total} {budget.currency} is {over} over the budget of {budget.limit}. "
        "Choose cheaper options or drop paid items."
    )
    return [Issue(code="over_budget", message=message)]


def normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def distinctive_words(place: str, destination: str) -> set[str]:
    excluded = GENERIC_PLACE_WORDS | set(WORD.findall(normalise(destination)))
    return {word for word in WORD.findall(normalise(place)) if len(word) >= 4} - excluded


def mentions(place: str, text: str, destination: str) -> bool:
    folded = normalise(text)
    if normalise(place) in folded:
        return True
    return any(word in folded for word in distinctive_words(place, destination))


def grounding_issue(item: Item, evidence: dict[str, str], destination: str) -> Issue | None:
    if not item.source_ids:
        return Issue(code="ungrounded", message="no source")
    unknown = [source for source in item.source_ids if source not in evidence]
    if unknown:
        return Issue(code="ungrounded", message=f"unknown ids {unknown}")
    if item.category == Category.TRANSPORT:
        return None
    cited = " ".join(evidence[source] for source in item.source_ids)
    if mentions(item.place, cited, destination):
        return None
    if not distinctive_words(item.place, destination) and normalise(item.place) not in normalise(
        cited
    ):
        return Issue(code="ungrounded", message="the name is too generic to verify")
    elsewhere = [key for key, text in evidence.items() if mentions(item.place, text, destination)]
    if elsewhere:
        message = (
            f"cited {', '.join(item.source_ids)} but the place appears in {', '.join(elsewhere)}"
        )
        return Issue(code="miscited", message=message, severity="soft")
    return Issue(code="ungrounded", message="not mentioned in any evidence")


def check_grounding(itinerary: Itinerary, evidence: dict[str, str]) -> list[Issue]:
    issues = []
    for day_number, item in items_of(itinerary):
        issue = grounding_issue(item, evidence, itinerary.destination)
        if issue:
            label = "is not grounded in the evidence" if issue.code == "ungrounded" else "was"
            text = f"Day {day_number} '{item.place}' {label} ({issue.message})."
            issues.append(issue.model_copy(update={"message": text}))
    return issues


def check_lodging(itinerary: Itinerary, request: TripRequest) -> list[Issue]:
    if request.day_count < 2:
        return []
    if any(item.category == Category.LODGING for _, item in items_of(itinerary)):
        return []
    message = "The plan has no accommodation for a multi-day trip; add lodging with a cost."
    return [Issue(code="no_lodging", message=message)]


def check_repeats(itinerary: Itinerary) -> list[Issue]:
    days_by_place: dict[str, set[int]] = {}
    for day_number, item in items_of(itinerary):
        if item.category in (Category.SIGHT, Category.ACTIVITY):
            days_by_place.setdefault(normalise(item.place), set()).add(day_number)
    repeated = sorted(place for place, days in days_by_place.items() if len(days) > 1)
    if not repeated:
        return []
    message = f"These places appear on more than one day: {', '.join(repeated)}. Use other places."
    return [Issue(code="repeated_place", message=message)]


def check_constraints(itinerary: Itinerary, request: TripRequest) -> list[Issue]:
    rules = []
    if Constraint.VEGETARIAN in request.constraints or Constraint.VEGAN in request.constraints:
        rules.append((Category.FOOD, MEAT_WORDS, "is not vegetarian"))
    if Constraint.VEGAN in request.constraints:
        rules.append((Category.FOOD, ANIMAL_WORDS, "is not vegan"))
    if Constraint.NO_FLIGHTS in request.constraints:
        rules.append((None, FLIGHT_WORDS, "uses a flight"))
    issues = []
    for day_number, item in items_of(itinerary):
        for category, pattern, problem in rules:
            if (category is None or item.category == category) and pattern.search(item_text(item)):
                message = f"Day {day_number} '{item.place}' {problem}."
                issues.append(Issue(code="constraint", message=message))
    return issues


def check_times(itinerary: Itinerary) -> list[Issue]:
    return [
        Issue(code="time", message=f"Day {day} '{item.place}' starts at {item.start_time}.")
        for day, item in items_of(itinerary)
        if item.start_time < EARLIEST_VISIT and item.category != Category.TRANSPORT
    ]


def check_leaks(itinerary: Itinerary) -> list[Issue]:
    leaked = [
        item.place for _, item in items_of(itinerary) if LEAKED_TOOL_SYNTAX.search(item_text(item))
    ]
    if not leaked:
        return []
    return [Issue(code="leaked_tool_syntax", message=f"Tool-call syntax in items: {leaked}.")]


def deterministic_issues(
    itinerary: Itinerary, evidence: dict[str, str], tolerance: float
) -> list[Issue]:
    request = itinerary.request
    return [
        *check_day_count(itinerary, request),
        *check_budget(itinerary, tolerance),
        *check_lodging(itinerary, request),
        *check_repeats(itinerary),
        *check_grounding(itinerary, evidence),
        *check_constraints(itinerary, request),
        *check_times(itinerary),
        *check_leaks(itinerary),
    ]
