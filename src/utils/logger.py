"""Logging setup."""

import logging
import logging.config
from pathlib import Path

import yaml


def setup_logging(config_path: str = "config/logging_config.yaml"):
    Path("logs").mkdir(exist_ok=True)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    logging.config.dictConfig(config)
    return logging.getLogger("src")
