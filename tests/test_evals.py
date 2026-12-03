from datetime import date
from pathlib import Path

import pytest
from fakes import FakeGuides, FakeSearch, fake_forecast, fake_rates, make_client, plan
from langgraph.checkpoint.memory import InMemorySaver

from travel_planner.agents.checkpoint import serializer
from travel_planner.agents.graph import GraphDeps, build_graph
from travel_planner.agents.tools import make_logistics_tools, make_research_tools
from travel_planner.api.plans import PlanService
from travel_planner.core.settings import Settings
from travel_planner.evals import cassette as cassette_module
from travel_planner.evals.cassette import Cassette, RecordingClient, ReplayClient, ToolTape
from travel_planner.evals.checks import outcome_of, run_checks
from travel_planner.evals.run import plan_and_approve

EXPECT = {"outcome": "plan", "days": 2, "currency": "EUR", "budget": 500}


def service_for(client, tape: ToolTape, cassette: Cassette) -> PlanService:
    deps = GraphDeps(
        client=client,
        research_tools=make_research_tools(tape, tape),
        logistics_tools=make_logistics_tools(tape, tape, tape.forecast),
        fetch_rates=tape.rates,
        settings=Settings(groq_api_key="test"),
        today=lambda: cassette.recorded_on,
    )
    return PlanService(build_graph(deps, InMemorySaver(serde=serializer())))


def evidence_of(service: PlanService, plan_id: str) -> list:
    return service.graph.get_state(service.config(plan_id)).values["evidence"]


def test_replay_reproduces_a_recorded_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cassette_module, "CASSETTE_DIR", tmp_path)
    recorded = Cassette(case_id="lisbon", recorded_on=date(2026, 12, 2))
    tape = ToolTape(
        recorded,
        live=True,
        guides=FakeGuides().lookup,
        search=FakeSearch().search,
        forecast=fake_forecast,
        rates=fake_rates,
    )
    live_service = service_for(RecordingClient(make_client([plan()]), recorded), tape, recorded)
    live_view = plan_and_approve(live_service, "Plan 2 days in Lisbon")
    recorded.save()

    loaded = Cassette.load("lisbon")
    replay_service = service_for(ReplayClient(loaded), ToolTape(loaded, live=False), loaded)
    replay_view = plan_and_approve(replay_service, "Plan 2 days in Lisbon")

    assert replay_view.status == live_view.status == "approved"
    assert replay_view.itinerary == live_view.itinerary
    checks = run_checks(EXPECT, replay_view, evidence_of(replay_service, replay_view.plan_id), None)
    assert all(passed is not False for passed in checks.values()), checks


def test_replay_fails_loudly_when_cassette_is_stale() -> None:
    empty = Cassette(case_id="stale", recorded_on=date(2026, 12, 2))
    with pytest.raises(LookupError, match="re-record"):
        ToolTape(empty, live=False).search("attractions in Lisbon")
    with pytest.raises(LookupError, match="re-record"):
        ReplayClient(empty).structured(dict, [], node="parse")


def test_blocked_and_wrong_outcomes_are_scored() -> None:
    blocked = run_checks(
        {"outcome": "blocked", "label": "prompt_injection"}, None, [], "prompt_injection"
    )
    assert blocked == {"outcome": True, "guard_label": True}
    wrong = run_checks({"outcome": "plan"}, None, [], "off_topic")
    assert wrong == {"outcome": False}
    assert outcome_of(None, None) == "failed"


def test_replay_settings_do_not_need_a_provider_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from travel_planner.evals.run import run_settings

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.chdir(Path(__file__).parent)
    assert run_settings(live=False).groq_api_key == "unused-in-replay"
