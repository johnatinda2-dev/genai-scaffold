"""Simple prompt chaining."""

from typing import List, Callable, Any


class PromptChain:
    """Run a sequence of prompts, passing output of one as input to the next."""

    def __init__(self, steps: List[Callable[[str], str]]):
        self.steps = steps

    def run(self, initial_input: str) -> str:
        result = initial_input
        for i, step in enumerate(self.steps, 1):
            print(f"[Chain] Step {i}/{len(self.steps)}")
            result = step(result)
        return result
