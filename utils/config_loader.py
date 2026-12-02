from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path = "config/config.yaml") -> dict[str, Any]:
    with open(config_path, encoding="utf-8") as file:
        return yaml.safe_load(file)
