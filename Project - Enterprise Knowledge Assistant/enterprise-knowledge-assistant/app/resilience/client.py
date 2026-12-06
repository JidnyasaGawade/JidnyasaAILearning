"""Shared HTTP client with connection pooling, reused across the app
instead of constructed per request — a client per request adds connection
setup latency to every call and can exhaust sockets under load.
"""

import threading

import httpx

from app.resilience import retry as retry_mod
from app.resilience.concurrency import ConcurrencyLimiter
from app.resilience.timeouts import DEFAULT, TimeoutConfig

_client: httpx.Client | None = None
_client_lock = threading.Lock()


def get_http_client(timeout: TimeoutConfig = DEFAULT) -> httpx.Client:
    """Returns the process-wide pooled client, creating it on first use."""
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(
                timeout=timeout.as_httpx_timeout(),
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            )
        return _client


def request_with_resilience(
    method: str,
    url: str,
    *,
    limiter: ConcurrencyLimiter | None = None,
    max_attempts: int = 3,
    **kwargs,
) -> httpx.Response:
    """Issues one HTTP call through the pooled client with retry-on-transient
    and an optional concurrency limiter.
    """

    def _do_call() -> httpx.Response:
        client = get_http_client()
        response = client.request(method, url, **kwargs)
        response.raise_for_status()
        return response

    def _run() -> httpx.Response:
        return retry_mod.call_with_retry(_do_call, max_attempts=max_attempts)

    if limiter is None:
        return _run()
    with limiter:
        return _run()
