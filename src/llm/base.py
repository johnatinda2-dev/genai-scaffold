"""Shared validation, offline transport and local execution limits."""
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
import math
import os
import re
from threading import Lock
from typing import Optional

from src.handlers.error_handler import BudgetError, ConfigError, InputError, ProviderError, handle_llm_errors
from src.llm.transport import HTTPSJSONTransport
from src.utils.rate_limiter import RateLimiter
from src.utils.budget import BudgetGuard


def bounded_int(value, minimum, maximum, label):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ConfigError(f"{label} must be an integer in the configured safe range.")
    return value


def bounded_float(value, minimum, maximum, label):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not minimum <= value <= maximum):
        raise ConfigError(f"{label} must be a finite number in the configured safe range.")
    return float(value)


class BaseLLMClient(ABC):
    """Text-only provider client. The default is deterministic local demonstration."""

    KEY_NAME = ""
    PROVIDER_NAME = ""

    def __init__(
        self, model: str, *, max_tokens: int = 4096, temperature: float = 0.7,
        timeout: float = 30, max_retries: int = 0, max_input_bytes: int = 32768,
        max_response_bytes: int = 262144, max_calls_per_minute: int = 6,
        max_calls_per_client: int = 20, live: bool = False, transport=None, budget=None,
    ):
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", model):
            raise ConfigError("Invalid model identifier.")
        self.model = model
        self.max_tokens = bounded_int(max_tokens, 1, 8192, "max_tokens")
        self.temperature = bounded_float(temperature, 0, 1, "temperature")
        self.timeout = bounded_float(timeout, 1, 60, "timeout")
        bounded_int(max_retries, 0, 0, "max_retries")  # no automatic charge/replay
        self.max_input_bytes = bounded_int(max_input_bytes, 128, 65536, "max_input_bytes")
        self.max_response_bytes = bounded_int(max_response_bytes, 1024, 1048576, "max_response_bytes")
        self.max_calls_per_client = bounded_int(max_calls_per_client, 1, 100, "max_calls_per_client")
        self._limiter = RateLimiter(bounded_int(max_calls_per_minute, 1, 60, "max_calls_per_minute"))
        self._calls = 0
        self._lock = Lock()
        if type(live) is not bool:
            raise ConfigError("live must be explicitly true or false.")
        self.live = live
        self._transport = transport
        self._api_key = None
        self._budget = budget
        if live:
            if os.environ.get("GENAI_ALLOW_LIVE") != "1":
                raise ConfigError("Live requests disabled. Explicit operator authorization is required.")
            self._api_key = os.environ.get(self.KEY_NAME)
            if (not self._api_key or self._api_key.startswith("your_")
                    or not re.fullmatch(r"[!-~]{1,512}", self._api_key)):
                raise ConfigError("The selected provider credential is missing or invalid.")
            if not isinstance(budget, BudgetGuard):
                raise ConfigError("Live requests require an explicit durable budget guard.")
            budget.validate(self.PROVIDER_NAME, self.model, self.max_input_bytes)
            self._transport = transport or HTTPSJSONTransport()

    def __repr__(self):
        return f"{self.__class__.__name__}(model={self.model}, mode={'live' if self.live else 'offline'})"

    def _validate_messages(self, messages):
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not 1 <= len(messages) <= 32:
            raise InputError("Provide between 1 and 32 text messages.")
        clean = []
        started = False
        bytes_used = 0
        for message in messages:
            if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
                raise InputError("Messages must contain exactly role and text content.")
            role, content = message["role"], message["content"]
            if role not in ("system", "user", "assistant") or not isinstance(content, str) or not content.strip():
                raise InputError("Invalid message role or empty/non-text content.")
            if role == "system":
                if started:
                    raise InputError("System messages must precede conversation turns.")
            else:
                if not started and role != "user":
                    raise InputError("Conversation must begin with a user turn.")
                started = True
            try:
                bytes_used += len(content.encode("utf-8"))
            except UnicodeError:
                raise InputError("Invalid text encoding.") from None
            if bytes_used > self.max_input_bytes:
                raise InputError("Text exceeded the configured input size limit.")
            clean.append({"role": role, "content": content})
        if not started or clean[-1]["role"] != "user":
            raise InputError("A conversation must end with a user turn.")
        return clean

    def _reserve(self):
        # Thread-safe reservation; failures count, so there is no free retry loop.
        with self._lock:
            if self._calls >= self.max_calls_per_client:
                raise BudgetError("Local client request budget reached. No additional request sent.")
            self._limiter.acquire()
            self._calls += 1

    def complete(self, prompt: str, system: Optional[str] = None, **kwargs) -> str:
        messages = ([{"role": "system", "content": system}] if system is not None else [])
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs)

    @handle_llm_errors
    def chat(self, messages, **kwargs) -> str:
        if set(kwargs) - {"max_tokens", "temperature"}:
            raise InputError("Unsupported completion option.")
        max_tokens = bounded_int(kwargs.get("max_tokens", self.max_tokens), 1, self.max_tokens, "max_tokens")
        temperature = bounded_float(kwargs.get("temperature", self.temperature), 0, 1, "temperature")
        clean = self._validate_messages(messages)
        if not self.live:
            # No provider access or implicit data transfer, even with credentials set.
            # This is visibly NOT a generated answer and never echoes the source.
            return f"[OFFLINE DEMO | {self.model}] Request validated; no model called."
        if os.environ.get("GENAI_ALLOW_LIVE") != "1":
            raise ConfigError("Live requests disabled.")
        self._reserve()
        self._budget.reserve(self.PROVIDER_NAME, self.model, self.max_input_bytes, max_tokens)
        if os.environ.get("GENAI_ALLOW_LIVE") != "1":
            raise ConfigError("Live requests disabled.")  # reservation retained if revoked while waiting
        text = self._request_text(clean, max_tokens=max_tokens, temperature=temperature)
        if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > self.max_response_bytes:
            raise ProviderError("Provider did not return bounded non-empty text.")
        return text

    @abstractmethod
    def _request_text(self, messages, *, max_tokens, temperature) -> str:
        """Return only a validated text response from a selected provider."""
