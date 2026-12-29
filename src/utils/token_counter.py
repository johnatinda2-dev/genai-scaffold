"""Approximate token counting."""


def estimate_tokens(text: str) -> int:
    """
    Very rough token estimate (works for English).
    For production use tiktoken or the provider's tokenizer.
    """
    return max(1, len(text) // 4)


def estimate_cost(tokens: int, price_per_1k: float = 0.005) -> float:
    """Estimate cost in USD."""
    return (tokens / 1000) * price_per_1k
