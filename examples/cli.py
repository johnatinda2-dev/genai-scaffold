"""Shared opt-in command line for the demo examples."""
import argparse
from src.llm.utils import get_llm_client
from src.utils.logger import setup_logging


def example_client():
    parser = argparse.ArgumentParser(description="Run a scaffold example; offline unless expressly enabled.")
    parser.add_argument("--config", default=None, help="Optional local model configuration YAML")
    parser.add_argument("--live", action="store_true", help="Permit real provider calls (also requires GENAI_ALLOW_LIVE=1 and selected provider credentials)")
    args = parser.parse_args()
    setup_logging()
    return get_llm_client(args.config, live=args.live)
