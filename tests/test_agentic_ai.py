import asyncio
import random

import pytest
from helpers import load_solution

scheduler = load_solution("04-agentic-ai/priority-task-scheduler")
inference = load_solution("04-agentic-ai/async-batch-inference")
memory = load_solution("04-agentic-ai/conversation-memory")

Task, Status = scheduler.Task, scheduler.Status


# Scheduler


def run_sync(tasks):
    return scheduler.run_tasks(tasks)


def run_async(tasks):
    return asyncio.run(scheduler.run_tasks_async(tasks, max_workers=1))


both_schedulers = pytest.mark.parametrize("run", [run_sync, run_async])


@both_schedulers
def test_priority_then_submission_order(run):
    order = []
    tasks = [
        Task(name, lambda _, name=name: order.append(name), priority)
        for name, priority in [("low", 9), ("first", 1), ("second", 1), ("urgent", 0)]
    ]
    run(tasks)
    assert order == ["urgent", "first", "second", "low"]


@both_schedulers
def test_dependencies_run_first_and_pass_results(run):
    results = run(
        [
            Task("sum", lambda r: r["a"] + r["b"], priority=0, depends_on=("a", "b")),
            Task("a", lambda _: 1, priority=5),
            Task("b", lambda _: 2, priority=9),
        ]
    )
    assert results["sum"].value == 3


@both_schedulers
def test_failure_skips_everything_downstream_only(run):
    results = run(
        [
            Task("broken", lambda _: 1 / 0, max_retries=2),
            Task("child", lambda _: 1, depends_on=("broken", "fine")),
            Task("grandchild", lambda _: 1, depends_on=("child",)),
            Task("fine", lambda _: 1),
        ]
    )
    assert results["broken"].attempts == 3
    assert isinstance(results["broken"].error, ZeroDivisionError)
    assert {name: r.status for name, r in results.items()} == {
        "broken": Status.FAILED,
        "child": Status.SKIPPED,
        "grandchild": Status.SKIPPED,
        "fine": Status.SUCCEEDED,
    }


@both_schedulers
def test_retry_can_succeed(run):
    attempts = iter([ValueError("flaky"), None])

    def flaky(_):
        if error := next(attempts):
            raise error
        return "ok"

    result = run([Task("flaky", flaky, max_retries=3)])["flaky"]
    assert (result.status, result.value, result.attempts) == (Status.SUCCEEDED, "ok", 2)


@both_schedulers
@pytest.mark.parametrize(
    ("edges", "message"),
    [
        ([("a", ()), ("a", ())], "duplicate"),
        ([("a", ("missing",))], "unknown"),
        ([("a", ("b",)), ("b", ("a",))], "cycle"),
    ],
)
def test_invalid_plans_are_rejected_before_running(run, edges, message):
    def action(_):
        raise AssertionError("nothing should run")

    with pytest.raises(ValueError, match=message):
        run([Task(name, action, depends_on=depends_on) for name, depends_on in edges])


@both_schedulers
def test_empty_plan(run):
    assert run([]) == {}


def test_async_scheduler_overlaps_up_to_the_limit():
    active = peak = 0

    async def work(_):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.005)
        active -= 1

    tasks = [Task(f"t{i}", work) for i in range(6)]
    results = asyncio.run(scheduler.run_tasks_async(tasks, max_workers=3))
    assert len(results) == 6
    assert peak == 3


# Batch inference


def test_batches_keep_order_and_respect_limits():
    active = peak = 0
    sizes = []

    async def model(batch):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        sizes.append(len(batch))
        await asyncio.sleep(0.001 * (10 - batch[0]))  # later batches finish first
        active -= 1
        return [x * 10 for x in batch]

    results = asyncio.run(
        inference.batch_inference(range(10), model, batch_size=3, max_concurrency=2)
    )
    assert [r.value for r in results] == [x * 10 for x in range(10)]
    assert sorted(sizes) == [1, 3, 3, 3]
    assert peak == 2


def test_failed_batch_does_not_affect_others():
    calls = 0

    async def model(batch):
        nonlocal calls
        if 2 in batch:
            calls += 1
            raise RuntimeError("bad batch")
        return batch

    results = asyncio.run(
        inference.batch_inference(range(6), model, batch_size=2, max_retries=2, backoff=0)
    )
    assert [r.ok for r in results] == [True, True, False, False, True, True]
    assert calls == 3


def test_timeout_then_retry_succeeds():
    calls = 0

    async def model(batch):
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(10)
        return batch

    results = asyncio.run(
        inference.batch_inference([1], model, timeout=0.02, max_retries=1, backoff=0)
    )
    assert results[0].value == 1


def test_wrong_output_count_is_an_error():
    async def model(batch):
        return batch[:-1]

    results = asyncio.run(inference.batch_inference([1, 2], model, max_retries=0))
    assert all(isinstance(r.error, ValueError) for r in results)


def test_batch_inference_empty_input():
    async def model(batch):
        raise AssertionError("should not be called")

    assert asyncio.run(inference.batch_inference([], model)) == []


def test_micro_batcher_groups_requests():
    sizes = []

    async def model(batch):
        sizes.append(len(batch))
        return [x + 1 for x in batch]

    async def main():
        async with inference.MicroBatcher(model, max_batch_size=4) as batcher:
            return await asyncio.gather(*(batcher.submit(i) for i in range(10)))

    assert asyncio.run(main()) == list(range(1, 11))
    assert sizes == [4, 4, 2]


def test_micro_batcher_reports_errors_and_closes():
    async def model(batch):
        raise RuntimeError("model down")

    async def main():
        async with inference.MicroBatcher(model) as batcher:
            results = await asyncio.gather(
                batcher.submit(1), batcher.submit(2), return_exceptions=True
            )
        with pytest.raises(RuntimeError, match="closed"):
            await batcher.submit(3)
        return results

    assert [str(error) for error in asyncio.run(main())] == ["model down", "model down"]


def test_micro_batcher_survives_a_cancelled_caller():
    seen = []

    async def model(batch):
        seen.extend(batch)
        return batch

    async def main():
        async with inference.MicroBatcher(model, max_wait=0.01) as batcher:
            cancelled = asyncio.create_task(batcher.submit("cancelled"))
            kept = asyncio.create_task(batcher.submit("kept"))
            await asyncio.sleep(0)
            cancelled.cancel()
            return await kept

    assert asyncio.run(main()) == "kept"
    assert seen == ["kept"]


# Conversation memory


def count_words(text):
    return len(text.split())


def test_old_messages_are_dropped_and_system_prompt_kept():
    chat = memory.ConversationMemory(7, system_prompt="be nice", count_tokens=count_words)
    for role, content in [
        ("user", "q1 x"),
        ("assistant", "a1 x"),
        ("user", "q2 x"),
        ("assistant", "a2 x"),
    ]:
        chat.add(role, content)
    # "a1 x" would fit, but it is dropped along with the question it answers.
    assert [m.content for m in chat.context()] == ["be nice", "q2 x", "a2 x"]
    assert chat.token_count == 6


def test_memory_matches_trim_messages():
    rng = random.Random(0)
    for _ in range(200):
        budget = rng.randint(5, 20)
        chat = memory.ConversationMemory(budget, count_tokens=count_words)
        history = []
        for _ in range(20):
            role = rng.choice(["user", "assistant", "tool"])
            content = " ".join(["w"] * rng.randint(0, 5))
            history.append(memory.Message(role, content))
            chat.add(role, content)
            assert chat.context() == memory.trim_messages(history, budget, count_words)
            assert chat.token_count <= budget


def test_summary_receives_dropped_messages_and_fits():
    calls = []

    def summarize(previous, dropped):
        calls.append((previous, [m.content for m in dropped]))
        return "far too many words for this summary"

    chat = memory.ConversationMemory(
        7, count_tokens=count_words, summarizer=summarize, summary_budget=3
    )
    for i in range(3):
        chat.add("user", f"question {i}")
        assert chat.token_count <= 7
    assert calls == [("", ["question 0"])]
    assert chat.context()[0] == memory.Message("system", "far too many")


def test_oversized_messages_are_rejected_without_side_effects():
    chat = memory.ConversationMemory(3, count_tokens=count_words)
    chat.add("user", "hello")
    with pytest.raises(ValueError):
        chat.add("user", "one two three four")
    assert [m.content for m in chat.context()] == ["hello"]


def test_memory_rejects_impossible_budgets():
    with pytest.raises(ValueError):
        memory.ConversationMemory(2, system_prompt="two words", count_tokens=count_words)
    with pytest.raises(ValueError):
        memory.ConversationMemory(100, summarizer=lambda previous, dropped: "")
