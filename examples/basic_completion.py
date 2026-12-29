"""Basic single-turn completion example."""
from examples.cli import example_client
from src.prompt_engineering.templates import render_template
from src.handlers.error_handler import LLMError


def main():
    try:
        client = example_client()
        rendered = render_template("summarize",
            text="Generative AI can help teams prototype and automate repetitive work. "
                 "Review outputs before making business decisions.")
        print("Mode:", "live" if client.live else "offline")
        print(client.complete(prompt=rendered["user"], system=rendered["system"]))
    except LLMError as error:
        # Public LLM errors exclude provider bodies and content.
        print(f"Unable to complete example: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
