"""Simple explicit two-step prompt chain."""
from examples.cli import example_client
from src.prompt_engineering.chainer import PromptChain
from src.handlers.error_handler import LLMError


def main():
    try:
        client = example_client()
        chain = PromptChain([
            lambda text: client.complete(f"Summarize in one sentence:\n\n{text}"),
            lambda text: client.complete(f"Extract key points:\n\n{text}"),
        ])
        print("Mode:", "live" if client.live else "offline")
        print(chain.run("Separating model clients and prompt logic makes software easier to maintain."))
    except LLMError as error:
        print(f"Unable to complete example: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
