import time
from typing import Dict, List


class SlidingWindowRateLimiter:
    """In-memory bounded sliding-window rate limiter keyed by client identifier (e.g., IP)."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60, max_buckets: int = 10000):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_buckets = max_buckets
        self._hits: Dict[str, List[float]] = {}

    def is_allowed(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        if len(self._hits) >= self.max_buckets and key not in self._hits:
            oldest_key = min(self._hits, key=lambda k: self._hits[k][-1] if self._hits[k] else 0.0)
            self._hits.pop(oldest_key, None)

        timestamps = [ts for ts in self._hits.get(key, []) if ts > cutoff]
        if len(timestamps) >= self.max_requests:
            self._hits[key] = timestamps
            return False

        timestamps.append(now)
        self._hits[key] = timestamps
        return True

    def reset(self) -> None:
        self._hits.clear()
