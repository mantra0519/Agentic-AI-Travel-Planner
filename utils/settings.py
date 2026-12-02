from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_provider: Literal["openai", "groq"] = "groq"

    openai_api_key: str | None = None
    groq_api_key: str | None = None

    gplaces_api_key: str | None = None
    tavily_api_key: str | None = None
    openweathermap_api_key: str | None = None

    backend_api_key: str | None = None
    admin_api_key: str | None = None
    dev_api_key: str | None = None

    allowed_origins: str = "http://localhost:8501"
    rate_limit_per_minute: int = 10
    daily_request_cap: int | None = None
    max_concurrent_agent_runs: int = 2
    cache_ttl_seconds: int = 1800
    agent_timeout_seconds: int = 150
    llm_max_tokens: int = 1500
    agent_history_window: int = 6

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
