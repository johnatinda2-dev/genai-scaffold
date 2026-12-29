"""Run a bounded, explicit sequence; no retries, hidden tools or automatic calls."""
from src.handlers.error_handler import InputError


class PromptChain:
    def __init__(self, steps):
        self.steps = tuple(steps)
        if not 1 <= len(self.steps) <= 10 or not all(callable(step) for step in self.steps):
            raise ValueError("Use 1–10 callable steps")

    def run(self, initial_input: str) -> str:
        result = initial_input
        for step in self.steps:
            if not isinstance(result, str) or not result or len(result.encode("utf-8")) > 65536:
                raise InputError("Chain input/output must be bounded text.")
            result = step(result)
        if not isinstance(result, str) or not result or len(result.encode("utf-8")) > 65536:
            raise InputError("Chain output must be bounded text.")
        return result
