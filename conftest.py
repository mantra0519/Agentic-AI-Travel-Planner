import os

TEST_ENV = {
    "MODEL_PROVIDER": "groq",
    "GROQ_API_KEY": "test-groq-key",
    "BACKEND_API_KEY": "test-backend-key",
    "ADMIN_API_KEY": "test-admin-key",
    "DEV_API_KEY": "",
    "ALLOWED_ORIGINS": "http://localhost:8000",
    "USAGE_DB_PATH": "data/test_usage.db",
    "OPENWEATHERMAP_API_KEY": "test-weather-key",
    "CHECKPOINT_URL": "memory",
    "TRACE_EXPORTER": "none",
    "TOOLS_TRANSPORT": "local",
    "CRITIC_LLM_ENABLED": "true",
}

os.environ.update(TEST_ENV)
