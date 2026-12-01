"""Configuration loading helpers."""

from pathlib import Path
from typing import Any, Dict, Union
import yaml


def load_config(config_path: Union[str, Path] = "configs/default.yaml") -> Dict[str, Any]:
    """Load YAML configuration file into a dictionary."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
