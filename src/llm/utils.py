"""Config over code, with a single provider-selection factory."""
from importlib.resources import files
from pathlib import Path
import yaml

from src.handlers.error_handler import ConfigError
from src.llm.base import BaseLLMClient
from src.llm.claude_client import ClaudeClient
from src.llm.gpt_client import GPTClient

PROVIDERS = {"claude": ClaudeClient, "gpt": GPTClient}
MODEL_KEYS = {"model", "max_tokens", "temperature"}
DEFAULT_KEYS = {"timeout", "max_retries", "max_input_bytes", "max_response_bytes",
                "max_calls_per_minute", "max_calls_per_client"}


def load_yaml(path, default_name):
    try:
        source = Path(path) if path is not None else files("config").joinpath(default_name)
        with source.open("rb") as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            raise ConfigError("Configuration exceeds the size limit.")
        result = yaml.safe_load(raw)
    except (OSError, yaml.YAMLError, UnicodeError):
        raise ConfigError("Unable to load valid YAML configuration.") from None
    if not isinstance(result, dict):
        raise ConfigError("Configuration must be a YAML mapping.")
    return result


def load_model_config(config_path=None) -> dict:
    config = load_yaml(config_path, "model_config.yaml")
    if set(config) - {"active_model", "claude", "gpt", "defaults"}:
        raise ConfigError("Unknown model configuration field.")
    if not isinstance(config.get("active_model"), str) or config["active_model"] not in PROVIDERS:
        raise ConfigError("active_model must be claude or gpt.")
    if not isinstance(config.get("defaults", {}), dict) or set(config.get("defaults", {})) - DEFAULT_KEYS:
        raise ConfigError("Unknown or invalid global defaults.")
    for name in PROVIDERS:
        settings = config.get(name)
        if not isinstance(settings, dict) or set(settings) - MODEL_KEYS or "model" not in settings:
            raise ConfigError("Provider settings must specify a model and known options.")
    return config


def get_llm_client(config_path=None, *, live=False, transport=None, budget=None) -> BaseLLMClient:
    """Default offline; live requires explicit opt-in, selected credential and durable budget."""
    config = load_model_config(config_path)
    active = config["active_model"]
    return PROVIDERS[active](**config.get("defaults", {}), **config[active],
                             live=live, transport=transport, budget=budget)
