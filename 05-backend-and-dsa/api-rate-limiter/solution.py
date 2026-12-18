"""API rate limiters: an exact sliding-window log and an O(1) token bucket."""

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

Clock = Callable[[], float]


@dataclass(frozen=True)
class Decision:
    allowed: bool
    remaining: int
    retry_after: float = 0.0  # seconds until a request can succeed; 0 if this one did


class SlidingWindowLimiter:
    """Allows at most ``limit`` requests per key in any ``window`` seconds."""

    def __init__(self, limit: int, window: float, clock: Clock = time.monotonic) -> None:
        if limit < 1 or window <= 0:
            raise ValueError("limit must be at least 1 and window must be positive")
        self._limit = limit
        self._window = window
        self._clock = clock
        self._requests: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> Decision:
        """Record a request for ``key`` if it is allowed. Rejected requests don't count."""
        with self._lock:
            now = self._clock()
            requests = self._requests[key]
            while requests and requests[0] + self._window <= now:
                requests.popleft()
            if len(requests) >= self._limit:
                return Decision(False, 0, requests[0] + self._window - now)
            requests.append(now)
            return Decision(True, self._limit - len(requests))


class TokenBucketLimiter:
    """Allows bursts of ``capacity`` and ``refill_rate`` requests per second on average."""

    def __init__(
        self, capacity: int, refill_rate: float, clock: Clock = time.monotonic
    ) -> None:
        if capacity < 1 or refill_rate <= 0:
            raise ValueError("capacity must be at least 1 and refill_rate must be positive")
        self._capacity = capacity
        self._refill_rate = refill_rate
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, updated at)
        self._lock = threading.Lock()

    def check(self, key: str) -> Decision:
        """Take one token from the bucket for ``key``, if there is one."""
        with self._lock:
            now = self._clock()
            tokens, updated_at = self._buckets.get(key, (float(self._capacity), now))
            # Refill on access, so no background timer is needed.
            tokens = min(self._capacity, tokens + (now - updated_at) * self._refill_rate)
            # Tolerate rounding error, so that waiting for retry_after is enough.
            allowed = tokens >= 1 - 1e-9
            if allowed:
                tokens = max(0.0, tokens - 1)
            self._buckets[key] = (tokens, now)
            if allowed:
                return Decision(True, int(tokens))
            return Decision(False, 0, (1 - tokens) / self._refill_rate)

    def remove_idle(self) -> int:
        """Forget keys whose bucket has refilled, and return how many. Call it periodically."""
        with self._lock:
            now = self._clock()
            full = [
                key
                for key, (tokens, updated_at) in self._buckets.items()
                if tokens + (now - updated_at) * self._refill_rate >= self._capacity
            ]
            for key in full:
                del self._buckets[key]
            return len(full)


if __name__ == "__main__":
    limiter = TokenBucketLimiter(capacity=3, refill_rate=10)
    for i in range(5):
        print(f"request {i + 1}:", limiter.check("user-1"))
    time.sleep(0.15)
    print("after a wait:", limiter.check("user-1"))
