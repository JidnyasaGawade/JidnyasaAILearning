"""In-flight call limiter, plus a sliding-window rate limiter aware of
requests-per-minute or tokens-per-minute budgets.

Parallelism and provider rate limits fight each other: capping in-flight
calls is what stops a burst of work from generating a wave of 429s.
"""

import threading
import time
from collections import deque


class ConcurrencyLimiter:
    """Bounds the number of in-flight calls. Use as a context manager."""

    def __init__(self, max_concurrency: int):
        self._semaphore = threading.Semaphore(max_concurrency)

    def __enter__(self) -> "ConcurrencyLimiter":
        self._semaphore.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._semaphore.release()
        return False


class RateLimiter:
    """Sliding-window limiter for requests-per-minute or tokens-per-minute.

    Call `acquire(cost)` before spending `cost` units (1 request, or N
    tokens); it blocks only as long as needed to stay under `limit` per
    `period_seconds`.
    """

    def __init__(self, limit: int, period_seconds: float = 60.0):
        self._limit = limit
        self._period = period_seconds
        self._events: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def acquire(self, cost: int = 1) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._events and self._events[0][0] <= now - self._period:
                    self._events.popleft()
                used = sum(c for _, c in self._events)
                if used + cost <= self._limit:
                    self._events.append((now, cost))
                    return
                wait_for = self._events[0][0] + self._period - now
            time.sleep(max(0.0, wait_for))
