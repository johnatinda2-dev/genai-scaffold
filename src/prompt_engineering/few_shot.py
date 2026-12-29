"""Few-shot example helper (all examples are caller-supplied text)."""
from src.handlers.error_handler import InputError


def build_few_shot_prompt(instruction, examples, query):
    if not isinstance(instruction, str) or not isinstance(query, str) or not isinstance(examples, (list, tuple)) or len(examples) > 10:
        raise InputError("Invalid or excessive few-shot examples.")
    parts = [instruction, ""]
    for i, ex in enumerate(examples, 1):
        if not isinstance(ex, dict) or set(ex) != {"input", "output"} or not all(isinstance(v, str) for v in ex.values()):
            raise InputError("Examples need text input and output.")
        parts.extend([f"Example {i}:", f"Input: {ex['input']}", f"Output: {ex['output']}", ""])
    parts.extend(["Now solve this:", f"Input: {query}", "Output:"])
    prompt = "\n".join(parts)
    if len(prompt.encode("utf-8")) > 65536:
        raise InputError("Few-shot prompt exceeded safe size.")
    return prompt
