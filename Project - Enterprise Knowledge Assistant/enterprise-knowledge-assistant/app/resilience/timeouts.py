"""Connect vs read timeouts, configured per call type, plus a wall-clock
time budget for multi-step operations.

Connect and read timeouts fail for different reasons and need different
fixes: a connect timeout means the peer or network is unreachable; a read
timeout means it accepted the connection but isn't sending data back fast
enough. A streaming call needs a much longer read timeout than a
single-shot JSON response — treating them the same is how a hung call
blocks a worker forever, since the default in most HTTP libraries is no
timeout at all.
"""

import time
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class TimeoutConfig:
    connect_seconds: float
    read_seconds: float
    write_seconds: float = 10.0
    pool_seconds: float = 10.0

    def as_httpx_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect_seconds,
            read=self.read_seconds,
            write=self.write_seconds,
            pool=self.pool_seconds,
        )


# Named presets per call type — a single-shot completion and a streamed one
# have very different read-timeout needs even against the same provider.
DEFAULT = TimeoutConfig(connect_seconds=5.0, read_seconds=30.0)
STREAMING = TimeoutConfig(connect_seconds=5.0, read_seconds=120.0)
EMBEDDING = TimeoutConfig(connect_seconds=5.0, read_seconds=15.0)
RERANK = TimeoutConfig(connect_seconds=3.0, read_seconds=10.0)


class TimeoutBudget:
    """Tracks how much wall-clock time remains for a multi-step operation.

    A single request handler (an SLA-bound triage or agent run) spends this
    budget across several downstream calls instead of giving each call the
    full timeout independently — if the API must answer in 30 seconds, no
    single model call gets to claim all 30.
    """

    def __init__(self, total_seconds: float):
        self._deadline = time.monotonic() + total_seconds

    def remaining(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    def exceeded(self) -> bool:
        return self.remaining() <= 0
