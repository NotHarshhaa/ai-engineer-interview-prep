from concurrent.futures import ThreadPoolExecutor

import pytest
from helpers import load_solution

limiter = load_solution("05-backend-and-dsa/api-rate-limiter")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


def test_sliding_window_has_no_boundary_burst(clock):
    limit = limiter.SlidingWindowLimiter(limit=2, window=10, clock=clock)
    clock.now = 8
    assert limit.check("a").remaining == 1
    clock.now = 9
    assert limit.check("a").remaining == 0
    clock.now = 11  # a fixed window would have reset at 10
    assert limit.check("a") == limiter.Decision(False, 0, retry_after=7)
    clock.now = 18
    assert limit.check("a").allowed


def test_token_bucket_allows_burst_then_refills(clock):
    bucket = limiter.TokenBucketLimiter(capacity=3, refill_rate=2, clock=clock)
    assert [bucket.check("a").allowed for _ in range(4)] == [True, True, True, False]
    assert bucket.check("a").retry_after == pytest.approx(0.5)
    clock.now = 0.5
    assert bucket.check("a").allowed
    assert not bucket.check("a").allowed
    clock.now = 100  # refills to capacity, never beyond it
    assert [bucket.check("a").allowed for _ in range(4)] == [True, True, True, False]


def test_waiting_for_retry_after_is_enough(clock):
    bucket = limiter.TokenBucketLimiter(capacity=1, refill_rate=3, clock=clock)
    window = limiter.SlidingWindowLimiter(limit=1, window=0.1, clock=clock)
    for limit in (bucket, window):
        assert limit.check("a").allowed
        for _ in range(100):
            clock.now += limit.check("a").retry_after
            assert limit.check("a").allowed


def test_keys_are_independent(clock):
    for limit in (
        limiter.SlidingWindowLimiter(1, 10, clock),
        limiter.TokenBucketLimiter(1, 1, clock),
    ):
        assert limit.check("a").allowed
        assert not limit.check("a").allowed
        assert limit.check("b").allowed


def test_remove_idle_only_forgets_full_buckets(clock):
    bucket = limiter.TokenBucketLimiter(capacity=2, refill_rate=1, clock=clock)
    bucket.check("old")
    clock.now = 1
    bucket.check("recent")
    assert bucket.remove_idle() == 1
    assert bucket.check("recent").remaining == 0


def test_limits_hold_across_threads(clock):
    for limit in (
        limiter.SlidingWindowLimiter(50, 10, clock),
        limiter.TokenBucketLimiter(50, 1, clock),
    ):
        with ThreadPoolExecutor(8) as pool:
            decisions = list(pool.map(lambda _: limit.check("a").allowed, range(500)))
        assert sum(decisions) == 50


@pytest.mark.parametrize(
    "create",
    [
        lambda: limiter.SlidingWindowLimiter(0, 1),
        lambda: limiter.SlidingWindowLimiter(1, 0),
        lambda: limiter.TokenBucketLimiter(0, 1),
        lambda: limiter.TokenBucketLimiter(1, 0),
    ],
)
def test_invalid_settings(create):
    with pytest.raises(ValueError):
        create()
