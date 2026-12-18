"""Async batch inference: static batches for a known list, micro-batching for live requests."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

InferBatch = Callable[[list[Any]], Awaitable[Sequence[Any]]]


@dataclass(frozen=True)
class InferenceResult:
    value: Any = None
    error: Exception | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


async def batch_inference(
    items: Sequence[Any],
    infer_batch: InferBatch,
    batch_size: int = 8,
    max_concurrency: int = 4,
    max_retries: int = 2,
    timeout: float | None = None,
    backoff: float = 0.1,
) -> list[InferenceResult]:
    """Run ``infer_batch`` over ``items`` and return one result per item, in order.

    A batch that still fails after its retries marks only its own items as failed.
    """
    if batch_size < 1 or max_concurrency < 1:
        raise ValueError("batch_size and max_concurrency must be at least 1")
    if max_retries < 0:
        raise ValueError("max_retries must not be negative")
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run(batch: list[Any]) -> list[InferenceResult]:
        for attempt in range(max_retries + 1):
            if attempt:
                # Back off outside the semaphore so that other batches can use the slot.
                await asyncio.sleep(backoff * 2 ** (attempt - 1))
            try:
                async with semaphore, asyncio.timeout(timeout):
                    outputs = await _infer(infer_batch, batch)
                return [InferenceResult(value=output) for output in outputs]
            except Exception as error:
                last_error = error
        return [InferenceResult(error=last_error) for _ in batch]

    batches = [list(items[i : i + batch_size]) for i in range(0, len(items), batch_size)]
    results = await asyncio.gather(*(run(batch) for batch in batches))
    return [result for batch in results for result in batch]


class MicroBatcher:
    """Groups concurrent single requests into batches, as a model server does.

    A batch is sent when it has ``max_batch_size`` requests, or ``max_wait`` seconds after
    its first one. Use it with ``async with``, so pending requests finish on exit.
    """

    def __init__(
        self,
        infer_batch: InferBatch,
        max_batch_size: int = 8,
        max_wait: float = 0.01,
        max_concurrency: int = 4,
    ) -> None:
        if max_batch_size < 1 or max_concurrency < 1:
            raise ValueError("max_batch_size and max_concurrency must be at least 1")
        self._infer_batch = infer_batch
        self._max_batch_size = max_batch_size
        self._max_wait = max_wait
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._pending: list[tuple[Any, asyncio.Future[Any]]] = []
        self._timer: asyncio.TimerHandle | None = None
        self._running: set[asyncio.Task[None]] = set()
        self._closed = False

    async def __aenter__(self) -> "MicroBatcher":
        return self

    async def __aexit__(self, *_: object) -> None:
        self._closed = True
        self._flush()
        await asyncio.gather(*self._running)

    async def submit(self, item: Any) -> Any:
        """Queue one item and wait for its result."""
        if self._closed:
            raise RuntimeError("the batcher is closed")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending.append((item, future))
        if len(self._pending) >= self._max_batch_size:
            self._flush()
        elif self._timer is None:
            self._timer = loop.call_later(self._max_wait, self._flush)
        return await future

    def _flush(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self._pending:
            batch, self._pending = self._pending, []
            task = asyncio.create_task(self._run(batch))
            self._running.add(task)  # the event loop keeps only a weak reference
            task.add_done_callback(self._running.discard)

    async def _run(self, batch: list[tuple[Any, asyncio.Future[Any]]]) -> None:
        async with self._semaphore:
            # A caller may have given up while its request was waiting.
            batch = [(item, future) for item, future in batch if not future.done()]
            if not batch:
                return
            try:
                outputs = await _infer(self._infer_batch, [item for item, _ in batch])
            except Exception as error:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(error)
            else:
                for (_, future), output in zip(batch, outputs):
                    if not future.done():
                        future.set_result(output)


async def _infer(infer_batch: InferBatch, batch: list[Any]) -> Sequence[Any]:
    outputs = await infer_batch(batch)
    if len(outputs) != len(batch):
        raise ValueError(f"model returned {len(outputs)} outputs for {len(batch)} inputs")
    return outputs


if __name__ == "__main__":

    async def fake_model(prompts: list[str]) -> list[str]:
        print(f"  batch of {len(prompts)}")
        await asyncio.sleep(0.05)
        return [prompt.upper() for prompt in prompts]

    async def main() -> None:
        prompts = [f"prompt {i}" for i in range(10)]
        print("static batches:")
        results = await batch_inference(prompts, fake_model, batch_size=4)
        print(" ", [result.value for result in results][:3], "...")

        print("micro-batching:")
        async with MicroBatcher(fake_model, max_batch_size=4) as batcher:
            values = await asyncio.gather(*(batcher.submit(prompt) for prompt in prompts))
        print(" ", values[:3], "...")

    asyncio.run(main())
