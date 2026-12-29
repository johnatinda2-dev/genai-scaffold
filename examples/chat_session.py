"""Multi-turn chat example."""
from examples.cli import example_client
from src.handlers.error_handler import LLMError


def main():
    try:
        client = example_client()
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of Kenya?"},
            {"role": "assistant", "content": "Nairobi."},
            {"role": "user", "content": "Which country is Nairobi in?"},
        ]
        print("Mode:", "live" if client.live else "offline")
        print(client.chat(messages))
    except LLMError as error:
        print(f"Unable to complete example: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
