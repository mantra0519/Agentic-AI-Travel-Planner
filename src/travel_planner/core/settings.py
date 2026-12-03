from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_provider: Literal["openai", "groq"] = "groq"

    openai_api_key: str | None = None
    groq_api_key: str | None = None

    tavily_api_key: str | None = None
    openweathermap_api_key: str | None = None

    backend_api_key: str | None = None
    admin_api_key: str | None = None
    dev_api_key: str | None = None

    allowed_origins: str = "http://localhost:8000"
    rate_limit_per_minute: int = 10
    daily_request_cap: int | None = None
    max_concurrent_agent_runs: int = 2
    cache_ttl_seconds: int = 1800
    agent_timeout_seconds: int = 240
    llm_max_tokens: int = 1500
    planner_max_tokens: int = 6000
    llm_max_retries: int = 2
    planner_models: str = "openai/gpt-oss-120b,openai/gpt-oss-20b"
    light_models: str = "openai/gpt-oss-20b,openai/gpt-oss-120b"
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    structured_output_method: Literal["json_schema", "function_calling"] = "json_schema"
    structured_output_strict: bool = True

    checkpoint_url: str = "sqlite:///data/checkpoints.db"
    tools_transport: Literal["local", "mcp"] = "local"
    retrieval_method: Literal["dense", "bm25", "hybrid"] = "dense"
    max_repair_rounds: int = 2
    max_edit_rounds: int = 3
    budget_tolerance: float = 0.05
    critic_llm_enabled: bool = True
    default_currency: str = "USD"
    evidence_chars: int = 1200

    @model_validator(mode="after")
    def check_provider_key(self) -> "Settings":
        if self.model_provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "MODEL_PROVIDER=openai requires OPENAI_API_KEY "
                "to be set in the environment/.env file."
            )
        if self.model_provider == "groq" and not self.groq_api_key:
            raise ValueError(
                "MODEL_PROVIDER=groq requires GROQ_API_KEY to be set in the environment/.env file."
            )
        return self

    @property
    def allowed_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
