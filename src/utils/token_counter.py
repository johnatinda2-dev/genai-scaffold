"""Rough planning estimates, not provider usage or a spending guarantee."""
import math


def estimate_tokens(text: str) -> int:
    """Rough text-only heuristic; multilingual text, framing and models vary."""
    if not isinstance(text, str):
        raise ValueError("Expected text")
    return (len(text.encode("utf-8")) + 3) // 4


def estimate_cost(tokens: int, price_per_1k: float | None = None) -> float:
    """Estimate USD at an explicitly supplied rate (never assume a live price)."""
    if type(tokens) is not int or tokens < 0:
        raise ValueError("Expected a non-negative token count")
    if (price_per_1k is None or isinstance(price_per_1k, bool)
            or not isinstance(price_per_1k, (float, int))
            or not math.isfinite(price_per_1k) or price_per_1k < 0):
        raise ValueError("Provide a verified, non-negative price per 1,000 tokens")
    return (tokens / 1000) * price_per_1k


def estimate_text_request(input_text: str, output_tokens: int, *,
                          input_price_per_1k: float, output_price_per_1k: float) -> dict:
    approximate_input = estimate_tokens(input_text)
    return {
        "estimate_only": True,
        "estimated_input_tokens": approximate_input,
        "reserved_output_tokens": output_tokens,
        "estimated_cost_usd": estimate_cost(approximate_input, input_price_per_1k)
                              + estimate_cost(output_tokens, output_price_per_1k),
    }
