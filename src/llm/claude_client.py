"""Anthropic Messages adapter. Initial system messages stay outside turns."""
from src.handlers.error_handler import ProviderError
from src.llm.base import BaseLLMClient


class ClaudeClient(BaseLLMClient):
    PROVIDER_NAME = "claude"
    KEY_NAME = "ANTHROPIC_API_KEY"

    def __init__(self, model="claude-sonnet-4-20250514", **kwargs):
        super().__init__(model, **kwargs)

    def _request_text(self, messages, *, max_tokens, temperature):
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                "messages": [m for m in messages if m["role"] != "system"]}
        systems = [m["content"] for m in messages if m["role"] == "system"]
        if systems:
            body["system"] = "\n\n".join(systems)
        data = self._transport.post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": self._api_key, "anthropic-version": "2023-06-01",
             "content-type": "application/json"},
            body, timeout=self.timeout, max_response_bytes=self.max_response_bytes,
        )
        try:
            if data["stop_reason"] not in ("end_turn", "stop_sequence"):
                raise ProviderError("Provider did not return a complete text answer.")
            if not isinstance(data["content"], list) or not all(
                block.get("type") == "text" and isinstance(block["text"], str)
                for block in data["content"]
            ):
                raise ProviderError("Expected provider text blocks only.")
            return "\n".join(block["text"] for block in data["content"])
        except (KeyError, TypeError, AttributeError):
            raise ProviderError("Unexpected Anthropic response format.") from None
