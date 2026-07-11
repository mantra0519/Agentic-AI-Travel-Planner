from functools import lru_cache
from typing import Literal, Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_provider: Literal["openai", "groq"] = "groq"

    openai_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None

    gplaces_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None
    openweathermap_api_key: Optional[str] = None

    backend_api_key: Optional[str] = None
    admin_api_key: Optional[str] = None
    # Requests authenticated with this key skip the rate limiter and daily cap
    # (but not the concurrency limit - that protects live Groq capacity, not policy).
    dev_api_key: Optional[str] = None

    allowed_origins: str = "http://localhost:8501"
    rate_limit_per_minute: int = 10
    # Hard ceiling on LLM-invoking requests per day; None disables the cap.
    daily_request_cap: Optional[int] = None
    # How many agent runs may call the LLM at the same time, regardless of caller.
    max_concurrent_agent_runs: int = 2
    cache_ttl_seconds: int = 1800
    agent_timeout_seconds: int = 150
    llm_max_tokens: int = 1500
    # How many recent (AI + tool-result) turns to keep in the agent's context,
    # beyond the original question - bounds token growth across long tool loops.
    agent_history_window: int = 6

    @model_validator(mode="after")
    def check_provider_key(self) -> "Settings":
        if self.model_provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "MODEL_PROVIDER=openai requires OPENAI_API_KEY to be set in the environment/.env file."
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
    """Load settings once per process; fails fast on missing required config."""
    return Settings()
