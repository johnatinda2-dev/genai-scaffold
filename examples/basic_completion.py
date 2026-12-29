"""Basic single-turn completion example."""

from src.llm.utils import get_llm_client
from src.prompt_engineering.templates import render_template
from src.utils.logger import setup_logging

logger = setup_logging()


def main():
    client = get_llm_client()
    logger.info(f"Using client: {client}")

    rendered = render_template(
        "summarize",
        text="Generative AI is transforming how software is built. "
             "Teams can now prototype faster, automate repetitive work, "
             "and create new product experiences that were previously impossible.",
    )

    response = client.complete(
        prompt=rendered["user"],
        system=rendered["system"],
    )
    print("\nResponse:\n", response)


if __name__ == "__main__":
    main()
