"""Metadata-only console logger; no log file or transcript by default."""
import logging
import logging.config
from src.llm.utils import load_yaml


def setup_logging(config_path=None):
    config = load_yaml(config_path, "logging_config.yaml")
    logging.config.dictConfig(config)
    return logging.getLogger("src")
