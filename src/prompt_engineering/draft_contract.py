"""Bounded, review-only draft contracts for text providers.

This is local application validation, not provider-enforced structured output
and not a guarantee of semantic correctness. No parsing recovery or retry.
"""
from dataclasses import dataclass
import json
import re
from types import MappingProxyType
from collections.abc import Mapping

from src.handlers.error_handler import ConfigError, InputError, ProviderError
from src.llm.base import BaseLLMClient

_MAX_BYTES = 65536
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")


@dataclass(frozen=True)
class TextField:
    """Nonempty text, or a nonempty array of bounded text items."""
    max_chars: int
    max_items: int = 0

    def __post_init__(self):
        if type(self.max_chars) is not int or not 1 <= self.max_chars <= 4000:
            raise ConfigError("Draft field character limit is invalid.")
        if type(self.max_items) is not int or not 0 <= self.max_items <= 12:
            raise ConfigError("Draft field item limit is invalid.")


def _reject():
    raise ProviderError("Draft does not match the required text contract.") from None


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _reject()
        result[key] = value
    return result


def _value(text, limit):
    if not isinstance(text, str) or not text.strip() or len(text) > limit:
        _reject()
    try:
        text.encode("utf-8")
    except UnicodeError:
        _reject()
    # Plain text still needs output-context escaping by consuming apps.
    if any(ord(c) < 32 and c not in "\n\t" for c in text):
        _reject()
    return text


class DraftContract:
    """Exact, flat JSON object; fields are not executable instructions."""

    def __init__(self, fields: Mapping[str, TextField], *, max_bytes: int = 16384):
        if (not isinstance(fields, Mapping) or not 1 <= len(fields) <= 12
                or any(not isinstance(k, str) or _NAME.fullmatch(k) is None
                       or not isinstance(v, TextField) for k, v in fields.items())):
            raise ConfigError("Invalid draft field definitions.")
        if type(max_bytes) is not int or not 128 <= max_bytes <= _MAX_BYTES:
            raise ConfigError("Invalid draft response byte limit.")
        self._fields = MappingProxyType(dict(fields))
        self._max_bytes = max_bytes

    def instruction(self) -> str:
        rules = {
            k: {"type": "array" if v.max_items else "string",
                "max_chars_per_item": v.max_chars,
                **({"max_items": v.max_items} if v.max_items else {})}
            for k, v in self._fields.items()
        }
        return ("Return one JSON object and nothing else. All keys are required; "
                "no additional keys. Use nonempty strings or nonempty string arrays. "
                "Do not invent factual details. Field constraints: "
                + json.dumps(rules, sort_keys=True, separators=(",", ":")))

    def validate(self, raw: str) -> dict:
        """Strictly validate one complete JSON response, without logging it."""
        if not isinstance(raw, str):
            _reject()
        try:
            if len(raw) > self._max_bytes or len(raw.encode("utf-8")) > self._max_bytes:
                _reject()
            data = json.loads(raw, object_pairs_hook=_object, parse_constant=lambda _: _reject())
        except (UnicodeError, ValueError, RecursionError):
            _reject()
        if not isinstance(data, dict) or set(data) != set(self._fields):
            _reject()
        draft = {}
        for k, field in self._fields.items():
            value = data[k]
            if field.max_items:
                if not isinstance(value, list) or not 1 <= len(value) <= field.max_items:
                    _reject()
                draft[k] = [_value(v, field.max_chars) for v in value]
            else:
                draft[k] = _value(value, field.max_chars)
        return draft

    def request(self, client: BaseLLMClient, source: str, *, task: str) -> dict:
        """Use the existing bounded client/guard; label only reviewable results.

        No model is called by an offline client. Live calls still require the
        existing explicit authorization, credentials and durable budget guard.
        """
        if not isinstance(client, BaseLLMClient):
            raise ConfigError("A scaffold client is required.")
        if not isinstance(task, str) or not task.strip():
            raise InputError("A nonempty application task is required.")
        # Caller owns task/contract; source is the selected, authorized input.
        response = client.complete(source, system=task + "\n\n" + self.instruction())
        if not client.live:
            return {"mode": "offline_demo", "draft": None, "review_required": True}
        return {"mode": "provider_draft", "draft": self.validate(response), "review_required": True}
