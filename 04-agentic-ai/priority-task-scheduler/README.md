# 10. Priority-Based Agent Task Scheduler

## Problem statement

Run an agent's tasks in priority order while respecting dependencies, passing results along, and handling failures.

## Concept

An agent's plan is a directed acyclic graph. Two structures drive the schedule:

- A **heap** holds the tasks that are ready, most urgent on top.
- A **count of unfinished dependencies** for each task. When it reaches zero, the task becomes ready (Kahn's topological sort).

## Approach

- **Sequential** (`run_tasks`): pop the most urgent ready task, run it, then release its dependents.
- **Concurrent** (`run_tasks_async`): the same graph with up to `max_workers` tasks in flight, for work that waits on LLM or tool calls.
- A failing task is retried up to `max_retries` times. If it still fails, everything downstream is `SKIPPED` and unrelated tasks carry on.

Lower numbers are more urgent, and ties run in submission order.

## Example

```python
run_tasks([
    Task("search", lambda _: ["doc1", "doc2"], priority=1),
    Task("summarize", lambda r: f"{len(r['search'])} docs", depends_on=("search",)),
])["summarize"].value  # "2 docs"
```

## Complexity

For V tasks and E dependencies, scheduling takes O(V log V + E) time, ignoring the tasks themselves, and O(V + E) space.

## Edge cases

- Duplicate names, unknown dependencies and cycles raise `ValueError` before anything runs.
- An empty plan returns `{}`.
- An urgent task still waits for a less urgent dependency.

## Interview follow-ups

1. **What is priority inversion?** An urgent task stuck behind a low-priority dependency. Fix it by letting the dependency inherit the higher priority.
2. **How do you prevent starvation?** Aging: raise a task's priority the longer it waits.
3. **How would you survive a crash?** Persist task state and make actions idempotent, since a task may run again after a restart.
4. **Should every error be retried?** No. Retry timeouts and rate limits, with backoff, but not invalid input.
