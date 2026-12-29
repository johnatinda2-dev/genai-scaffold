"""OpenAI GPT client."""

from typing import Dict, List, Optional

from src.llm.base import BaseLLMClient


class GPTClient(BaseLLMClient):
    """Client for OpenAI GPT models."""

    def __init__(self, model: str = "gpt-4o", **kwargs):
        super().__init__(model=model, **kwargs)
        # In real usage: self.client = openai.OpenAI()
        self._client = None  # placeholder

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Single completion call."""
        print(f"[GPT] model={self.model} | system={bool(system)}")
        return f"[GPT mock response for: {prompt[:60]}...]"

    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> str:
        """Multi-turn chat."""
        print(f"[GPT] chat with {len(messages)} messages")
        return f"[GPT mock chat response]"
