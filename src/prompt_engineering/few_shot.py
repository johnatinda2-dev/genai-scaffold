"""Few-shot example helpers."""

from typing import List, Dict


def build_few_shot_prompt(
    instruction: str,
    examples: List[Dict[str, str]],
    query: str,
) -> str:
    """
    Build a few-shot prompt.

    examples: list of {"input": ..., "output": ...}
    """
    parts = [instruction, ""]

    for i, ex in enumerate(examples, 1):
        parts.append(f"Example {i}:")
        parts.append(f"Input: {ex['input']}")
        parts.append(f"Output: {ex['output']}")
        parts.append("")

    parts.append("Now solve this:")
    parts.append(f"Input: {query}")
    parts.append("Output:")

    return "\n".join(parts)
