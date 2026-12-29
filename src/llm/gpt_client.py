"""OpenAI Chat Completions text client; no tools, files or streaming."""
from src.handlers.error_handler import ProviderError
from src.llm.base import BaseLLMClient


class GPTClient(BaseLLMClient):
    PROVIDER_NAME = "gpt"
    KEY_NAME = "OPENAI_API_KEY"

    def __init__(self, model="gpt-4o", **kwargs):
        super().__init__(model, **kwargs)

    def _request_text(self, messages, *, max_tokens, temperature):
        data = self._transport.post(
            "https://api.openai.com/v1/chat/completions",
            {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            {"model": self.model, "messages": messages, "max_completion_tokens": max_tokens,
             "temperature": temperature, "store": False},
            timeout=self.timeout, max_response_bytes=self.max_response_bytes,
        )
        try:
            choice = data["choices"][0]
            message = choice["message"]
            if choice["finish_reason"] != "stop" or message.get("refusal"):
                raise ProviderError("Provider did not return a complete text answer.")
            return message["content"]
        except (KeyError, TypeError, IndexError, AttributeError):
            raise ProviderError("Unexpected OpenAI response format.") from None
