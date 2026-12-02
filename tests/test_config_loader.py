from travel_planner.core.config import load_config


def test_load_config_returns_llm_section():
    config = load_config()
    assert "llm" in config
    assert "openai" in config["llm"]
    assert "groq" in config["llm"]
    assert config["llm"]["groq"]["provider"] == "groq"
