"""Explicitly enabled, scoped, bounded in-memory response cache.

Not wired into provider calls. Outputs can be sensitive: keep disabled unless
the caller owns the lifetime/scope and knows the data is safe to retain.
"""
import hashlib
import json
import time
from collections import OrderedDict
from threading import Lock


class ResponseCache:
    def __init__(self, cache_dir=None, *, enabled=False, scope=None, ttl_seconds=60, max_entries=64):
        if cache_dir is not None:
            raise ValueError("Disk caching of model data is not supported")
        if enabled and (not isinstance(scope, str) or not scope.strip()):
            raise ValueError("Enabled cache needs an explicit ownership scope")
        if type(ttl_seconds) is not int or not 1 <= ttl_seconds <= 3600:
            raise ValueError("Invalid TTL")
        if type(max_entries) is not int or not 1 <= max_entries <= 512:
            raise ValueError("Invalid cache size")
        self.enabled, self.scope = enabled, scope
        self.ttl_seconds, self.max_entries = ttl_seconds, max_entries
        self._values = OrderedDict()
        self._lock = Lock()

    def _key(self, prompt, model, options):
        # Callers must include provider, mode, system prompt, version and settings in options.
        normalized = json.dumps([self.scope, prompt, model, options], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get(self, prompt: str, model: str, *, options: dict | None = None):
        if not self.enabled:
            return None
        key = self._key(prompt, model, options)
        with self._lock:
            entry = self._values.pop(key, None)
            if not entry or entry[0] <= time.monotonic():
                return None
            self._values[key] = entry
            return entry[1]

    def set(self, prompt: str, model: str, response: str, *, options: dict | None = None):
        if not self.enabled:
            return
        if not isinstance(response, str) or len(response.encode("utf-8")) > 65536:
            raise ValueError("Cache response is not bounded text")
        key = self._key(prompt, model, options)
        with self._lock:
            self._values.pop(key, None)
            self._values[key] = (time.monotonic() + self.ttl_seconds, response)
            while len(self._values) > self.max_entries:
                self._values.popitem(last=False)

    def clear(self):
        with self._lock:
            self._values.clear()
