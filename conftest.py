import os

# Deterministic test config, set before any app module is imported.
# Uses setdefault so a developer's real .env values are never overridden if already exported.
os.environ.setdefault("MODEL_PROVIDER", "groq")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("BACKEND_API_KEY", "test-backend-key")
os.environ.setdefault("ADMIN_API_KEY", "test-admin-key")
os.environ.setdefault("ALLOWED_ORIGINS", "http://localhost:8501")
os.environ.setdefault("USAGE_DB_PATH", "data/test_usage.db")
os.environ.setdefault("GPLACES_API_KEY", "")
os.environ.setdefault("OPENWEATHERMAP_API_KEY", "test-weather-key")
