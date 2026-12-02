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
