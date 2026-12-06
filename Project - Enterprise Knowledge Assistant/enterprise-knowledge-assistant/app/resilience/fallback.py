"""Degraded paths and secondary-model fallback.

When a dependency's breaker is open, or the primary provider errors, fall
back to a secondary path rather than failing the whole request.
"""

import logging
from collections.abc import Callable
from typing import TypeVar

from app.resilience.breaker import CircuitOpenError

logger = logging.getLogger(__name__)

T = TypeVar("T")


def call_with_fallback(primary: Callable[[], T], fallback: Callable[[], T]) -> T:
    """Runs `primary`; on failure (including an open circuit), runs `fallback`."""
    try:
        return primary()
    except (CircuitOpenError, Exception) as exc:  # noqa: BLE001
        logger.warning("primary path failed (%s), falling back", exc)
        return fallback()
