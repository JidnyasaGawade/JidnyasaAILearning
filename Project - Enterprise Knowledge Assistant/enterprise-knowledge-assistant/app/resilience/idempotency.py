"""Idempotency keys, a dedupe store, and a safe-retry wrapper.

Retrying a write without an idempotency key can duplicate its side effect.
This gives every write a stable key and a store to check before repeating
it, so a retried call is safe rather than merely convenient.
"""

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


def make_idempotency_key(*parts: str) -> str:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return f"idem_{digest[:32]}"


@dataclass
class _Entry:
    result: object
    expires_at: float


class InMemoryIdempotencyStore:
    """Process-local dedupe store. Swap for a Redis/Postgres-backed store in
    projects that run multiple worker processes.
    """

    def __init__(self, ttl_seconds: float = 3600.0):
        self._ttl = ttl_seconds
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> object | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry.expires_at < time.monotonic():
                del self._entries[key]
                return None
            return entry.result

    def set(self, key: str, result: object) -> None:
        with self._lock:
            self._entries[key] = _Entry(result=result, expires_at=time.monotonic() + self._ttl)


def run_idempotent(store: InMemoryIdempotencyStore, key: str, fn: Callable[[], T]) -> T:
    """Runs `fn` at most once per `key` within the store's TTL."""
    cached = store.get(key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    result = fn()
    store.set(key, result)
    return result
