import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest
from fakes import (
    FakeChatClient,
    item,
    lisbon_extraction,
    make_client,
    make_service,
    plan,
)
from langgraph.checkpoint.sqlite import SqliteSaver

from travel_planner.agents.checkpoint import serializer, state_types
from travel_planner.agents.nodes.critic import CriticReview, SoftIssue
from travel_planner.agents.nodes.planner import PlannerOutput
from travel_planner.agents.nodes.review import ReviewDecision
from travel_planner.api.plans import PlanConflictError, PlanFailedError, PlanNotFoundError
from travel_planner.domain.itinerary import DayDraft


def nodes(view) -> list[str]:
    return [step.node for step in view.steps]


def test_happy_path_routes_through_specialists_and_waits_for_approval() -> None:
    client = make_client([plan()])
    view = make_service(client).start("Plan 2 days in Lisbon for 2, 500 EUR")

    assert view.status == "awaiting_approval"
    assert nodes(view) == ["parse", "researcher", "logistics", "planner", "budget", "critic"]
    assert [e for e in view.usage.tool_calls] == [
        "search_guides",
        "search_guides",
        "search_guides",
        "get_weather_forecast",
        "search_transport",
        "fetch_rates",
    ]
    assert view.itinerary.budget.total == Decimal("180.00")
    assert view.itinerary.budget.status == "within"
    assert [source.id for source in view.itinerary.sources] == ["S1", "S3"]
    assert view.issues == []


def test_approve_resumes_and_finishes() -> None:
    service = make_service(make_client([plan()]))
    started = service.start("Plan 2 days in Lisbon")

    approved = service.decide(started.plan_id, ReviewDecision(action="approve"))

    assert approved.status == "approved"
    assert nodes(approved)[-1] == "human_review"
    assert "# Lisbon, 2 days" in approved.markdown


def test_over_budget_plan_is_repaired_at_most_twice() -> None:
    client = make_client([plan(day_cost="400")])
    view = make_service(client).start("Plan 2 days in Lisbon")

    assert client.calls.count("planner") == 3
    assert view.status == "awaiting_approval"
    assert [issue.code for issue in view.issues] == ["over_budget"]
    assert "Fix these problems" in client.prompts["planner"][1]
    assert "Previous draft" in client.prompts["planner"][2]


def test_repair_fixes_ungrounded_items() -> None:
    client = make_client([plan(sources=["S99"]), plan()])
    view = make_service(client).start("Plan 2 days in Lisbon")

    assert client.calls.count("planner") == 2
    assert "not grounded" in client.prompts["planner"][1]
    assert view.issues == []


def test_blocking_soft_issue_triggers_repair_but_minor_one_does_not() -> None:
    blocking = CriticReview(issues=[SoftIssue(message="Museum closed on Mondays", blocking=True)])
    client = make_client([plan()], critic=[blocking, CriticReview()])
    view = make_service(client).start("Plan 2 days in Lisbon")

    assert client.calls.count("planner") == 2
    assert view.issues == []


def test_wrong_day_count_is_a_hard_issue() -> None:
    client = make_client([plan(days=1), plan(days=2)])
    view = make_service(client).start("Plan 2 days in Lisbon")
    assert "The plan has 1 days but the trip is 2 days" in client.prompts["planner"][1]
    assert view.issues == []


def test_non_travel_message_ends_without_research() -> None:
    client = FakeChatClient(structured={"parse": [lisbon_extraction(is_travel_request=False)]})
    view = make_service(client).start("What is the capital of France?")

    assert view.status == "needs_clarification"
    assert client.calls == ["parse"]


def test_missing_duration_asks_for_clarification() -> None:
    client = FakeChatClient(structured={"parse": [lisbon_extraction(num_days=None)]})
    view = make_service(client).start("Plan a trip to Lisbon")

    assert view.status == "needs_clarification"
    assert "dates or num_days" in view.message


def test_infeasible_request_skips_repairs_and_shows_pushback() -> None:
    pushback = PlannerOutput(feasibility="infeasible", pushback="Flights alone cost 600 USD.")
    client = make_client([pushback])
    view = make_service(client).start("7 days in Paris for 100 USD with flights")

    assert view.status == "awaiting_approval"
    assert view.itinerary is None
    assert view.markdown == "Flights alone cost 600 USD."
    assert client.calls.count("planner") == 1
    assert "critic" in nodes(view)


def test_edit_reruns_planner_with_traveller_instructions() -> None:
    client = make_client([plan(), plan(day_cost="10")])
    service = make_service(client)
    started = service.start("Plan 2 days in Lisbon")

    edited = service.decide(
        started.plan_id, ReviewDecision(action="edit", instructions="Cheaper sights please")
    )

    assert edited.status == "awaiting_approval"
    assert "Traveller's change request: Cheaper sights please" in client.prompts["planner"][-1]
    assert edited.itinerary.budget.total == Decimal("120.00")


def test_researcher_without_tool_calls_uses_default_queries() -> None:
    client = make_client([plan()])
    client.tool_outputs["researcher"] = [[]]
    view = make_service(client).start("Plan 2 days in Lisbon")

    researcher = next(step for step in view.steps if step.node == "researcher")
    assert researcher.tool_calls == ["search_guides"] * 3
    assert "sleep" in researcher.note


def test_decide_rejects_unknown_and_finished_plans() -> None:
    service = make_service(make_client([plan()]))
    with pytest.raises(PlanNotFoundError):
        service.decide("missing", ReviewDecision(action="approve"))

    started = service.start("Plan 2 days in Lisbon")
    service.decide(started.plan_id, ReviewDecision(action="approve"))
    with pytest.raises(PlanConflictError):
        service.decide(started.plan_id, ReviewDecision(action="approve"))


def test_sqlite_checkpoint_survives_a_new_graph_instance(tmp_path: Path) -> None:
    database = tmp_path / "checkpoints.db"
    first = make_service(
        make_client([plan()]),
        SqliteSaver(sqlite3.connect(database, check_same_thread=False), serde=serializer()),
    )
    started = first.start("Plan 2 days in Lisbon")

    second = make_service(
        make_client([plan()]),
        SqliteSaver(sqlite3.connect(database, check_same_thread=False), serde=serializer()),
    )
    restored = second.get(started.plan_id)
    assert restored.status == "awaiting_approval"
    assert restored.itinerary.budget.total == Decimal("180.00")

    approved = second.decide(started.plan_id, ReviewDecision(action="approve"))
    assert approved.status == "approved"


def test_graph_failure_marks_plan_failed_and_keeps_state() -> None:
    service = make_service(FakeChatClient(structured={}))
    with pytest.raises(PlanFailedError) as failure:
        service.start("Plan 2 days in Lisbon")

    failed = service.get(failure.value.plan_id)
    assert failed.status == "failed"
    assert "AssertionError" in failed.message


def test_state_types_cover_every_model_stored_in_checkpoints() -> None:
    allowed = set(state_types())
    for name in ("Evidence", "Step", "Issue"):
        assert ("travel_planner.agents.state", name) in allowed
    for module, name in [
        ("travel_planner.domain.trip", "TripRequest"),
        ("travel_planner.domain.itinerary", "Itinerary"),
        ("travel_planner.domain.itinerary", "Category"),
        ("travel_planner.core.llm", "LLMCall"),
    ]:
        assert (module, name) in allowed


def test_llm_facing_time_schema_is_plain_hh_mm() -> None:
    schema = PlannerOutput.model_json_schema()
    start_time = schema["$defs"]["ItemDraft"]["properties"]["start_time"]
    assert start_time["type"] == "string"
    assert "format" not in start_time


def test_missing_required_searches_are_added_after_model_calls() -> None:
    client = make_client([plan()])
    view = make_service(client).start("Plan 2 days in Lisbon")

    researcher = next(step for step in view.steps if step.node == "researcher")
    assert researcher.tool_calls == ["search_guides"] * 3
    assert researcher.note == "added required calls: [('search_guides', 'sleep')]"


def test_plan_without_lodging_is_repaired() -> None:
    client = make_client(
        [
            plan(lodging="0", days=2).model_copy(
                update={
                    "days": [
                        DayDraft(day_number=n, items=[item(10, f"Sight {n}", "40", ["S1"])])
                        for n in (1, 2)
                    ]
                }
            ),
            plan(),
        ]
    )
    view = make_service(client).start("Plan 2 days in Lisbon")
    assert "no accommodation" in client.prompts["planner"][1]
    assert view.issues == []


def test_planner_prompt_states_the_exact_day_count() -> None:
    client = make_client([plan()])
    make_service(client).start("Plan 2 days in Lisbon")
    assert "return exactly 2 entries in days, numbered 1 to 2" in client.prompts["planner"][0]


def test_long_trips_are_planned_in_chunks_of_three_days() -> None:
    client = make_client(
        [plan(days=3), plan(days=2, first_sight=4)], parse=[lisbon_extraction(num_days=5)]
    )
    view = make_service(client).start("Plan 5 days in Lisbon")

    assert client.calls.count("planner") == 2
    assert "Plan days 1 to 3 of 5" in client.prompts["planner"][0]
    assert "Plan days 4 to 5 of 5" in client.prompts["planner"][1]
    assert (
        "do not repeat: Sight 1, Hotel Lisboa Plaza, Sight 2, Sight 3"
        in client.prompts["planner"][1]
    )
    assert [day.day_number for day in view.itinerary.days] == [1, 2, 3, 4, 5]
    assert view.issues == []


def test_infeasible_first_chunk_stops_planning() -> None:
    pushback = PlannerOutput(feasibility="infeasible", pushback="Too expensive.")
    client = make_client([pushback], parse=[lisbon_extraction(num_days=6)])
    make_service(client).start("Plan 6 days in Lisbon")
    assert client.calls.count("planner") == 1
