"""Transient-vs-permanent error classification, backoff with jitter, and a
hard cap on attempts.

Retrying is only safe when the failure is transient. Retry on 429, 5xx and
timeouts; never retry a 400 or a 401 — that is a bug being hidden, not a
fault being handled.
"""

import random
import time
from collections.abc import Callable
from typing import TypeVar

import httpx

T = TypeVar("T")

TRANSIENT_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ConnectError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in TRANSIENT_STATUS_CODES
    return False


def backoff_delay(attempt: int, base: float = 0.5, cap: float = 20.0) -> float:
    """Exponential backoff with full jitter, capped at `cap` seconds."""
    exp = min(cap, base * (2**attempt))
    return random.uniform(0, exp)


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 20.0,
) -> T:
    """Runs `fn`, retrying only on transient failures, up to `max_attempts`."""
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - reclassified below
            last_exc = exc
            if not is_transient(exc) or attempt == max_attempts - 1:
                raise
            time.sleep(backoff_delay(attempt, base_delay, max_delay))
    raise last_exc  # pragma: no cover - loop always returns or raises
