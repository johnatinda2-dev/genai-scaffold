"""Anthropic Claude client."""

from typing import Dict, List, Optional

from src.llm.base import BaseLLMClient


class ClaudeClient(BaseLLMClient):
    """Client for Anthropic Claude models."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", **kwargs):
        super().__init__(model=model, **kwargs)
        # In real usage: self.client = anthropic.Anthropic()
        self._client = None  # placeholder

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Single completion call."""
        # Placeholder implementation
        print(f"[Claude] model={self.model} | system={bool(system)}")
        return f"[Claude mock response for: {prompt[:60]}...]"

    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> str:
        """Multi-turn chat."""
        print(f"[Claude] chat with {len(messages)} messages")
        return f"[Claude mock chat response]"
