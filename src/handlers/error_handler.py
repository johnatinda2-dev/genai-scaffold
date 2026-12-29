"""Centralized error handling for LLM calls."""

import logging
from functools import wraps
from typing import Callable, TypeVar, Any

logger = logging.getLogger(__name__)

T = TypeVar("T")


def handle_llm_errors(func: Callable[..., T]) -> Callable[..., T]:
    """Decorator that catches and logs LLM-related errors."""

    @wraps(func)
    def wrapper(*args, **kwargs) -> T:
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"LLM call failed in {func.__name__}: {e}", exc_info=True)
            # You can re-raise, return a fallback, or raise a custom exception
            raise

    return wrapper
