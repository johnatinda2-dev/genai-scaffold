"""Thread-safe, monotonic, process-local sliding-window request limiter."""
import math
import time
from collections import deque
from threading import Lock

from src.handlers.error_handler import RateLimitError


class RateLimiter:
    def __init__(self, max_calls: int, period: float = 60.0, *, clock=time.monotonic):
        if type(max_calls) is not int or not 1 <= max_calls <= 10000:
            raise ValueError("Invalid request limit")
        if isinstance(period, bool) or not isinstance(period, (float, int)) or not math.isfinite(period) or not 0 < period <= 86400:
            raise ValueError("Invalid rate period")
        self.max_calls = max_calls
        self.period = period
        self.calls = deque()
        self.lock = Lock()
        self.clock = clock

    def acquire(self):
        """Fail immediately rather than blocking a worker or retrying recursively."""
        with self.lock:
            now = self.clock()
            while self.calls and self.calls[0] <= now - self.period:
                self.calls.popleft()
            if len(self.calls) >= self.max_calls:
                raise RateLimitError("Local request rate limit reached; try again later.")
            self.calls.append(now)
