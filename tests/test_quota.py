from collections.abc import Iterator

import pytest
from fakes import FakeChatClient, ScriptedGuard, lisbon_extraction, make_client, make_service, plan
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from travel_planner.agents.nodes.parse import RequestExtraction
from travel_planner.api.app import app
from travel_planner.api.plans import QUOTA_MESSAGE, PlanFailedError
from travel_planner.core.llm import FallbackClient, QuotaExhaustedError

MESSAGES = [HumanMessage("Plan 2 days in Lisbon")]


class RateLimited(Exception):
    status_code = 429


class Limited:
    def __init__(self, name: str, message: str = "tokens per minute") -> None:
        self.model_name = name
        self.message = message
        self.calls = 0

    def structured(self, *args: object, **kwargs: object):
        self.calls += 1
        raise RateLimited(f"Rate limit reached on {self.message}")

    call_tools = structured


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def working(name: str) -> FakeChatClient:
    client = FakeChatClient(structured={"parse": [lisbon_extraction()]})
    client.model_name = name
    return client


def test_rate_limited_model_falls_back_to_the_next() -> None:
    first, second = Limited("big"), working("small")
    output, _ = FallbackClient([first, second]).structured(
        RequestExtraction, MESSAGES, node="parse"
    )
    assert output.destination == "Lisbon"
    assert first.calls == 1


def test_daily_limit_skips_the_model_until_the_cooldown_ends() -> None:
    clock = Clock()
    first, second = Limited("big", "tokens per day (TPD)"), working("small")
    client = FallbackClient([first, second], clock=clock)
    client.structured(RequestExtraction, MESSAGES, node="parse")
    client.structured(RequestExtraction, MESSAGES, node="parse")
    assert first.calls == 1
    clock.now += 16 * 60
    client.structured(RequestExtraction, MESSAGES, node="parse")
    assert first.calls == 2


def test_all_models_limited_raises_quota_exhausted() -> None:
    with pytest.raises(QuotaExhaustedError):
        FallbackClient([Limited("a"), Limited("b")]).structured(
            RequestExtraction, MESSAGES, node="parse"
        )


def test_other_errors_are_not_swallowed() -> None:
    class Broken(Limited):
        def structured(self, *args: object, **kwargs: object):
            raise ValueError("bad schema")

    with pytest.raises(ValueError, match="bad schema"):
        FallbackClient([Broken("a"), working("b")]).structured(
            RequestExtraction, MESSAGES, node="parse"
        )


def test_exhausted_quota_gives_a_clear_message() -> None:
    service = make_service(FallbackClient([Limited("a"), Limited("b")]))
    with pytest.raises(PlanFailedError) as failure:
        service.start("Plan 2 days in Lisbon")
    assert service.get(failure.value.plan_id).message == QUOTA_MESSAGE


def test_light_client_handles_everything_but_planning() -> None:
    planner = make_client([plan()])
    light = make_client([plan()])
    make_service(planner, light_client=light).start("Plan 2 days in Lisbon")
    assert planner.calls == ["planner"]
    assert "planner" not in light.calls
    assert {"parse", "researcher", "logistics", "critic"} <= set(light.calls)


@pytest.fixture
def browser() -> Iterator[TestClient]:
    with TestClient(app) as client:
        app.state.guard = ScriptedGuard()
        yield client


def test_home_page_links_recorded_examples(browser: TestClient) -> None:
    page = browser.get("/").text
    assert 'href="/examples/lisbon_3d_eur"' in page


def test_example_page_replays_without_model_calls(browser: TestClient) -> None:
    page = browser.get("/examples/lisbon_3d_eur").text
    assert "Recorded example" in page
    assert 'class="pass"' in page
    assert "/approve" not in page
    assert browser.get("/examples/nope").status_code == 404
