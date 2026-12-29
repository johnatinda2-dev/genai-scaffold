"""Public, content-free errors for LLM operations."""
import logging
from functools import wraps
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class LLMError(RuntimeError):
    """A safe message intended for callers; never contains provider bodies."""


class ConfigError(LLMError):
    pass


class InputError(LLMError):
    pass


class RateLimitError(LLMError):
    pass


class BudgetError(LLMError):
    pass


class ProviderError(LLMError):
    """Provider or transport failure. The status is safe metadata."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def handle_llm_errors(func: Callable[..., T]) -> Callable[..., T]:
    """Log only the fact of a failure, not its message, traceback or arguments."""
    @wraps(func)
    def wrapper(*args, **kwargs) -> T:
        try:
            return func(*args, **kwargs)
        except LLMError:
            logger.warning("LLM operation failed")
            raise
        except Exception:
            logger.warning("Unexpected LLM operation failure")
            raise ProviderError("LLM operation could not be completed.") from None
    return wrapper
