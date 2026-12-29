"""LLM helper utilities."""

from typing import Any

import yaml
from pathlib import Path

from src.llm.base import BaseLLMClient
from src.llm.claude_client import ClaudeClient
from src.llm.gpt_client import GPTClient


def load_model_config(config_path: str = "config/model_config.yaml") -> dict:
    """Load model configuration from YAML."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_llm_client(config_path: str = "config/model_config.yaml") -> BaseLLMClient:
    """
    Factory: return the correct LLM client based on config.
    This is the single place that decides which model to use.
    """
    config = load_model_config(config_path)
    active = config.get("active_model", "claude").lower()

    if active == "claude":
        settings = config.get("claude", {})
        return ClaudeClient(**settings)
    elif active == "gpt":
        settings = config.get("gpt", {})
        return GPTClient(**settings)
    else:
        raise ValueError(f"Unknown active_model: {active}")
