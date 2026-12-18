# 11. Asynchronous Batch Inference

## Problem statement

Send many inputs to a model efficiently: batch them, limit how many batches run at once, keep the results in order, and don't let one failure lose the rest.

## Concept

A GPU processes a batch in much less time than the same items one by one. Calls mostly wait on I/O, so `asyncio` can overlap them, and a semaphore keeps the number in flight within what the server allows.

## Approach

- **Known list** (`batch_inference`): split into fixed batches and run them concurrently, each with a timeout and retries with exponential backoff.
- **Live traffic** (`MicroBatcher`): requests arrive one at a time. Collect them until the batch is full or `max_wait` passes, then give each caller its own result.

`max_wait` trades latency for throughput: waiting longer fills batches better but delays the first request in each.

## Example

```python
async def model(prompts):
    return [p.upper() for p in prompts]

results = await batch_inference(["a", "b", "c"], model, batch_size=2)
[r.value for r in results]  # ["A", "B", "C"]
```

## Complexity

For n items, batch size b, concurrency c and t seconds per batch: about `⌈⌈n / b⌉ / c⌉ · t` seconds. Space is O(n).

## Edge cases

- Empty input returns `[]`.
- A failed batch returns an error for each of its items, and the others still succeed.
- A model returning the wrong number of outputs is an error, never a silent misalignment.
- If a caller cancels, the rest of its micro-batch is unaffected.

## Interview follow-ups

1. **What is continuous batching?** LLM servers such as vLLM add and remove sequences at every generated token, so short outputs don't wait for long ones.
2. **Why add jitter to backoff?** Otherwise clients that failed together also retry together. This version omits it to stay deterministic.
3. **One bad input fails its whole batch. What can you do?** Split the batch in half and retry each half until the bad item is isolated.
4. **Why not threads?** They work for blocking clients, but coroutines are far cheaper when thousands of calls are waiting.
