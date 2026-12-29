"""Simple prompt chaining example."""

from src.llm.utils import get_llm_client
from src.prompt_engineering.chainer import PromptChain
from src.utils.logger import setup_logging

logger = setup_logging()


def main():
    client = get_llm_client()

    def summarize(text: str) -> str:
        return client.complete(f"Summarize in one sentence:\n\n{text}")

    def extract_key_points(text: str) -> str:
        return client.complete(f"Extract 3 key points as a bullet list:\n\n{text}")

    chain = PromptChain([summarize, extract_key_points])

    long_text = (
        "Building generative AI products requires careful architecture. "
        "Separating model clients, prompt logic, and utilities makes the "
        "system easier to maintain and allows switching providers with "
        "minimal changes."
    )

    result = chain.run(long_text)
    print("\nFinal result:\n", result)


if __name__ == "__main__":
    main()
