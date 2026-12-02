import pytest
from langchain_groq import ChatGroq

from travel_planner.core.llm import ModelLoader


def test_groq_loader_uses_model_from_config() -> None:
    loader = ModelLoader(model_provider="groq")

    llm = loader.load_llm()

    assert isinstance(llm, ChatGroq)
    assert llm.model_name == loader.config["llm"]["groq"]["model_name"]


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported model provider"):
        ModelLoader(model_provider="anthropic")


def test_provider_schema_rejection_is_retried_with_feedback() -> None:
    from unittest.mock import MagicMock

    from langchain_core.messages import HumanMessage
    from pydantic import BaseModel

    from travel_planner.core.llm import LangChainChatClient

    class Answer(BaseModel):
        value: int

    runnable = MagicMock()
    runnable.invoke.side_effect = [
        RuntimeError("Error code: 400 - tool_use_failed: parameters did not match schema"),
        {"raw": None, "parsed": Answer(value=3), "parsing_error": None},
    ]
    model = MagicMock()
    model.bind.return_value.with_structured_output.return_value = runnable
    client = LangChainChatClient(model, "fake", max_tokens=100)

    answer, _ = client.structured(Answer, [HumanMessage("hi")], node="test")

    assert answer.value == 3
    retry_messages = runnable.invoke.call_args_list[1].args[0]
    assert "did not match schema" in retry_messages[-1].content


def test_other_provider_errors_are_not_retried() -> None:
    from unittest.mock import MagicMock

    from langchain_core.messages import HumanMessage
    from pydantic import BaseModel

    from travel_planner.core.llm import LangChainChatClient

    runnable = MagicMock()
    runnable.invoke.side_effect = RuntimeError("Error code: 401 - invalid api key")
    model = MagicMock()
    model.bind.return_value.with_structured_output.return_value = runnable
    client = LangChainChatClient(model, "fake", max_tokens=100)

    with pytest.raises(RuntimeError, match="401"):
        client.structured(BaseModel, [HumanMessage("hi")], node="test")
    assert runnable.invoke.call_count == 1
