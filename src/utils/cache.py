"""Simple file-based response cache."""

import hashlib
import json
from pathlib import Path
from typing import Optional


class ResponseCache:
    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, prompt: str, model: str) -> str:
        raw = f"{model}::{prompt}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, prompt: str, model: str) -> Optional[str]:
        path = self.cache_dir / f"{self._key(prompt, model)}.json"
        if path.exists():
            data = json.loads(path.read_text())
            return data.get("response")
        return None

    def set(self, prompt: str, model: str, response: str):
        path = self.cache_dir / f"{self._key(prompt, model)}.json"
        path.write_text(json.dumps({"prompt": prompt, "model": model, "response": response}, indent=2))
