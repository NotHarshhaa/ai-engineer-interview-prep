# 13. API Rate Limiter

## Problem statement

Limit how often each client can call an API. For a rejected request, say how long to wait.

## Concept

| Algorithm | Idea | Trade-off |
|---|---|---|
| Fixed window | Count per calendar window | Simple, but allows twice the limit around a boundary |
| Sliding-window log | Store each request's time | Exact, but uses memory per request |
| Token bucket | Tokens refill steadily and each request takes one | Constant memory, and allows controlled bursts |

## Approach

- **Exact** (`SlidingWindowLimiter`): a deque of timestamps per key. Drop the expired ones, then count the rest.
- **Optimized** (`TokenBucketLimiter`): two numbers per key, refilled from the elapsed time on each request.

Both hold a lock, because checking and updating must happen as one step. Both take a `clock`, so the tests never sleep.

## Example

```python
limiter = TokenBucketLimiter(capacity=2, refill_rate=1)
limiter.check("user-1")  # Decision(allowed=True, remaining=1, retry_after=0.0)
limiter.check("user-1")  # allowed
limiter.check("user-1")  # rejected, with retry_after of about 1 second
```

## Complexity

| Version | Time per request | Space per key |
|---|---|---|
| Sliding-window log | O(1) amortized | O(limit) |
| Token bucket | O(1) | O(1) |

## Edge cases

- Clients are independent of each other.
- Rejected requests don't count against the limit.
- A monotonic clock is used, so changes to the system time have no effect.
- Idle keys stay in memory. `TokenBucketLimiter.remove_idle` clears them; the sliding-window version has no equivalent.

## Interview follow-ups

1. **How do you enforce a limit across several servers?** Keep the state in Redis and update it with a Lua script, so that read-and-write is atomic.
2. **What should the API return?** Status 429 with a `Retry-After` header.
3. **What if Redis is down?** Choose deliberately. Failing open keeps the service up; failing closed protects it from abuse.
4. **How do you limit LLM usage fairly?** Charge by tokens rather than requests: reserve an estimate, then correct it once the real count is known.
