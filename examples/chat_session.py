"""Multi-turn chat example."""

from src.llm.utils import get_llm_client
from src.utils.logger import setup_logging

logger = setup_logging()


def main():
    client = get_llm_client()
    logger.info(f"Using client: {client}")

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of Kenya?"},
    ]

    response = client.chat(messages)
    print("\nAssistant:", response)


if __name__ == "__main__":
    main()
