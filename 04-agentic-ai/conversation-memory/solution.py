"""Conversation memory that always fits a token budget."""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

TokenCounter = Callable[[str], int]
Summarizer = Callable[[str, list["Message"]], str]


@dataclass(frozen=True)
class Message:
    role: str  # "system", "user", "assistant" or "tool"
    content: str


def estimate_tokens(text: str) -> int:
    """Rough estimate for English: 4 characters per token. Use a real tokenizer in production."""
    return (len(text) + 3) // 4


def trim_messages(
    messages: Sequence[Message], budget: int, count_tokens: TokenCounter = estimate_tokens
) -> list[Message]:
    """Return the most recent messages that fit in ``budget``.

    If anything is dropped, the result starts at a user message, so that it never opens
    with a reply whose question is gone.
    """
    start, used = len(messages), 0
    while start > 0:
        cost = count_tokens(messages[start - 1].content)
        if used + cost > budget:
            break
        used += cost
        start -= 1
    if start > 0:
        while start < len(messages) and messages[start].role != "user":
            start += 1
    return list(messages[start:])


class ConversationMemory:
    """Incremental version of ``trim_messages`` with a pinned system prompt.

    With a ``summarizer``, dropped messages are folded into a running summary instead of
    being lost. It is called with the previous summary and the messages being dropped.
    """

    def __init__(
        self,
        budget: int,
        system_prompt: str = "",
        count_tokens: TokenCounter = estimate_tokens,
        summarizer: Summarizer | None = None,
        summary_budget: int = 0,
    ) -> None:
        if summarizer and summary_budget < 1:
            raise ValueError("a summarizer needs a summary_budget of at least 1")
        self._count_tokens = count_tokens
        self._system_prompt = system_prompt
        self._summarizer = summarizer
        self._summary_budget = summary_budget if summarizer else 0
        # The summary's share is reserved up front, so a summary never evicts messages.
        self._message_budget = budget - count_tokens(system_prompt) - self._summary_budget
        if self._message_budget < 1:
            raise ValueError("budget leaves no room for messages")

        self.summary = ""
        self._messages: deque[tuple[Message, int]] = deque()
        self._message_tokens = 0
        self._has_evicted = False

    @property
    def token_count(self) -> int:
        """Tokens used by everything ``context`` returns."""
        fixed = self._count_tokens(self._system_prompt) + self._count_tokens(self.summary)
        return fixed + self._message_tokens

    def add(self, role: str, content: str) -> None:
        """Append a message, dropping the oldest ones if the budget is exceeded."""
        tokens = self._count_tokens(content)
        if tokens > self._message_budget:
            raise ValueError(f"message needs {tokens} tokens; the limit is {self._message_budget}")
        self._messages.append((Message(role, content), tokens))
        self._message_tokens += tokens

        evicted = []
        while self._message_tokens > self._message_budget:
            evicted.append(self._evict_oldest())
        while self._has_evicted and self._messages and self._messages[0][0].role != "user":
            evicted.append(self._evict_oldest())
        if evicted and self._summarizer:
            self.summary = self._fit_summary(self._summarizer(self.summary, evicted))

    def context(self) -> list[Message]:
        """Return the messages to send to the model."""
        context = []
        if self._system_prompt:
            context.append(Message("system", self._system_prompt))
        if self.summary:
            context.append(Message("system", self.summary))
        return context + [message for message, _ in self._messages]

    def _evict_oldest(self) -> Message:
        message, tokens = self._messages.popleft()
        self._message_tokens -= tokens
        self._has_evicted = True
        return message

    def _fit_summary(self, summary: str) -> str:
        """Cut words off the end: a summarizer may ignore the limit it was given."""
        words = summary.split()
        while words and self._count_tokens(" ".join(words)) > self._summary_budget:
            words.pop()
        return " ".join(words)


if __name__ == "__main__":

    def topics(previous: str, dropped: list[Message]) -> str:
        """Stand-in for an LLM call that summarizes the dropped messages."""
        asked = [message.content for message in dropped if message.role == "user"]
        return " ".join([previous or "Earlier questions:", *asked])

    memory = ConversationMemory(
        budget=45, system_prompt="Be helpful.", summarizer=topics, summary_budget=20
    )
    for question, answer in [
        ("What is RAG?", "Retrieval-augmented generation."),
        ("What is BPE?", "A subword tokenization method."),
        ("What is LSH?", "Locality-sensitive hashing."),
    ]:
        memory.add("user", question)
        memory.add("assistant", answer)
    for message in memory.context():
        print(f"{message.role:10} {message.content}")
    print("tokens:", memory.token_count)
