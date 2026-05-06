from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

LOGGER_NAME = "bot_detection"


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """Return a configured project logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_seed(seed: int) -> None:
    """Set common random seeds used by numpy and Python."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_parent_dir(path: str | Path) -> Path:
    """Create parent directory for a path and return it as a Path object."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Mapping[str, Any], path: str | Path) -> None:
    """Save a JSON-serializable mapping with stable formatting."""
    path = ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
