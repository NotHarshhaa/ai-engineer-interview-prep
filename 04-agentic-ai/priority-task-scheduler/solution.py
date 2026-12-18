"""Priority task scheduler with dependencies and retries: sequential, then concurrent."""

import asyncio
import heapq
import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any


class Status(Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"  # something it depends on did not succeed


@dataclass(frozen=True)
class Task:
    """A unit of agent work. A lower ``priority`` number runs first.

    ``action`` receives the results of the tasks in ``depends_on``, keyed by name.
    """

    name: str
    action: Callable[[Mapping[str, Any]], Any]
    priority: int = 0
    depends_on: tuple[str, ...] = ()
    max_retries: int = 0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must not be negative")


@dataclass(frozen=True)
class Result:
    status: Status
    value: Any = None
    error: Exception | None = None
    attempts: int = 0


class _TaskGraph:
    """Tracks which tasks are ready. Shared by both schedulers."""

    def __init__(self, tasks: Iterable[Task]) -> None:
        self.tasks: dict[str, Task] = {}
        for task in tasks:
            if task.name in self.tasks:
                raise ValueError(f"duplicate task name: {task.name}")
            self.tasks[task.name] = task
        self._order = {name: i for i, name in enumerate(self.tasks)}
        self._dependents: dict[str, list[str]] = {name: [] for name in self.tasks}
        self._waiting_for: dict[str, int] = {}
        for task in self.tasks.values():
            dependencies = set(task.depends_on)
            for dependency in dependencies:
                if dependency not in self.tasks:
                    raise ValueError(f"{task.name} depends on unknown task: {dependency}")
                self._dependents[dependency].append(task.name)
            self._waiting_for[task.name] = len(dependencies)
        self._check_for_cycles()

        self.results: dict[str, Result] = {}
        self._ready: list[tuple[int, int, str]] = []
        for name, count in self._waiting_for.items():
            if count == 0:
                self._push(name)

    def _check_for_cycles(self) -> None:
        """Kahn's algorithm: tasks in a cycle never reach zero dependencies."""
        waiting = dict(self._waiting_for)
        stack = [name for name, count in waiting.items() if count == 0]
        visited = 0
        while stack:
            visited += 1
            for dependent in self._dependents[stack.pop()]:
                waiting[dependent] -= 1
                if waiting[dependent] == 0:
                    stack.append(dependent)
        if visited != len(self.tasks):
            stuck = sorted(name for name, count in waiting.items() if count > 0)
            raise ValueError(f"dependency cycle blocks: {', '.join(stuck)}")

    def _push(self, name: str) -> None:
        # Submission order breaks ties, so equal priorities are first in, first out.
        heapq.heappush(self._ready, (self.tasks[name].priority, self._order[name], name))

    def pop_ready(self) -> Task | None:
        return self.tasks[heapq.heappop(self._ready)[2]] if self._ready else None

    def inputs_for(self, task: Task) -> dict[str, Any]:
        return {name: self.results[name].value for name in task.depends_on}

    def complete(self, name: str, result: Result) -> None:
        """Record a result, then release or skip the tasks that were waiting for it."""
        finished = [(name, result)]
        while finished:
            name, result = finished.pop()
            self.results[name] = result
            for dependent in self._dependents[name]:
                self._waiting_for[dependent] -= 1
                if self._waiting_for[dependent]:
                    continue
                dependencies = self.tasks[dependent].depends_on
                if all(self.results[d].status is Status.SUCCEEDED for d in dependencies):
                    self._push(dependent)
                else:
                    finished.append((dependent, Result(Status.SKIPPED)))


def run_tasks(tasks: Iterable[Task]) -> dict[str, Result]:
    """Run tasks one at a time, always picking the most urgent one that is ready."""
    graph = _TaskGraph(tasks)
    while task := graph.pop_ready():
        inputs = graph.inputs_for(task)
        for attempt in range(1, task.max_retries + 2):
            try:
                result = Result(Status.SUCCEEDED, task.action(inputs), attempts=attempt)
                break
            except Exception as error:
                result = Result(Status.FAILED, error=error, attempts=attempt)
        graph.complete(task.name, result)
    return graph.results


async def run_tasks_async(tasks: Iterable[Task], max_workers: int = 4) -> dict[str, Result]:
    """Run independent tasks concurrently, starting the most urgent first.

    Actions may be sync or async. A sync action blocks the event loop while it runs.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    graph = _TaskGraph(tasks)
    running: dict[asyncio.Task[Result], str] = {}
    try:
        while True:
            while len(running) < max_workers and (task := graph.pop_ready()):
                attempt = _run_with_retries(task, graph.inputs_for(task))
                running[asyncio.create_task(attempt)] = task.name
            if not running:
                return graph.results
            done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for finished in done:
                graph.complete(running.pop(finished), finished.result())
    finally:
        for unfinished in running:  # only reached with work left if we were cancelled
            unfinished.cancel()


async def _run_with_retries(task: Task, inputs: Mapping[str, Any]) -> Result:
    for attempt in range(1, task.max_retries + 2):
        try:
            value = task.action(inputs)
            if inspect.isawaitable(value):
                value = await value
            return Result(Status.SUCCEEDED, value, attempts=attempt)
        except Exception as error:
            result = Result(Status.FAILED, error=error, attempts=attempt)
    return result


if __name__ == "__main__":
    plan = [
        Task("log", lambda _: "logged", priority=9),
        Task("search", lambda _: ["doc1", "doc2"], priority=1),
        Task("summarize", lambda r: f"{len(r['search'])} docs", depends_on=("search",)),
        Task("broken", lambda _: 1 / 0, priority=5, max_retries=2),
        Task("report", lambda _: "never runs", depends_on=("broken",)),
    ]
    for name, result in run_tasks(plan).items():
        print(f"{name:10} {result.status.value:10} {result.value or result.error or ''}")
