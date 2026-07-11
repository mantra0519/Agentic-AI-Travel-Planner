from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.agentic_workflow import GraphBuilder


def _build_graph_builder():
    return GraphBuilder(model_provider="groq")


def test_trim_history_keeps_everything_under_the_window():
    gb = _build_graph_builder()
    messages = [
        HumanMessage(content="Plan a trip to Rome"),
        AIMessage(content="", tool_calls=[{"name": "get_current_weather", "args": {}, "id": "1"}]),
        ToolMessage(content="sunny", tool_call_id="1"),
        AIMessage(content="Here is your plan"),
    ]
    trimmed = gb._trim_history(messages)
    assert trimmed == messages


def test_trim_history_drops_oldest_turns_but_keeps_original_question():
    gb = _build_graph_builder()
    gb_window = 2

    messages = [HumanMessage(content="Plan a trip to Rome")]
    for i in range(5):
        messages.append(
            AIMessage(content="", tool_calls=[{"name": "tool", "args": {}, "id": str(i)}])
        )
        messages.append(ToolMessage(content=f"result {i}", tool_call_id=str(i)))
    messages.append(AIMessage(content="Final answer"))

    from utils.settings import get_settings

    get_settings.cache_clear()
    import os

    os.environ["AGENT_HISTORY_WINDOW"] = str(gb_window)
    try:
        trimmed = gb._trim_history(messages)
    finally:
        del os.environ["AGENT_HISTORY_WINDOW"]
        get_settings.cache_clear()

    # Original question always survives, and only the last `window` turns remain.
    assert trimmed[0] == messages[0]
    assert trimmed[-1] == messages[-1]
    assert len(trimmed) < len(messages)


def test_trim_history_never_splits_a_tool_call_from_its_result():
    gb = _build_graph_builder()
    messages = [HumanMessage(content="Plan a trip to Rome")]
    for i in range(8):
        messages.append(
            AIMessage(content="", tool_calls=[{"name": "tool", "args": {}, "id": str(i)}])
        )
        messages.append(ToolMessage(content=f"result {i}", tool_call_id=str(i)))

    trimmed = gb._trim_history(messages)

    for i, msg in enumerate(trimmed):
        if isinstance(msg, ToolMessage):
            assert isinstance(trimmed[i - 1], AIMessage)
