import os
from typing import Literal, get_args

from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from travel_planner.core.config import load_config
from travel_planner.core.log import logger
from travel_planner.core.settings import get_settings

Provider = Literal["groq", "openai"]


class ModelLoader:
    def __init__(self, model_provider: str = "groq") -> None:
        if model_provider not in get_args(Provider):
            raise ValueError(f"Unsupported model provider: {model_provider}")
        self.model_provider = model_provider
        self.config = load_config()

    def model_name(self) -> str:
        return self.config["llm"][self.model_provider]["model_name"]

    def load_llm(self) -> BaseChatModel:
        model_name = self.model_name()
        max_tokens = get_settings().llm_max_tokens
        logger.info("Loading LLM provider=%s model=%s", self.model_provider, model_name)
        if self.model_provider == "groq":
            return ChatGroq(
                model=model_name, api_key=os.getenv("GROQ_API_KEY"), max_tokens=max_tokens
            )
        return ChatOpenAI(
            model=model_name, api_key=os.getenv("OPENAI_API_KEY"), max_tokens=max_tokens
        )
