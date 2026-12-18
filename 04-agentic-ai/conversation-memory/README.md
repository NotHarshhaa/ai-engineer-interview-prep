# 12. Conversation Memory with a Token Budget

## Problem statement

Store a conversation so that what is sent to the model never exceeds a token budget, while keeping the system prompt and the most recent messages.

## Concept

Models have a fixed context window, and every token costs money and time. When history outgrows the budget, the oldest messages are the usual ones to drop. They can be discarded, or compressed into a summary.

## Approach

- **From scratch** (`trim_messages`): walk backwards from the newest message and stop when the next one doesn't fit.
- **Optimized** (`ConversationMemory`): a deque with a running token total, so adding a message doesn't recount the history.
- **Optional summary**: dropped messages go to a `summarizer` you supply, usually an LLM call. Its space is reserved in advance.

After anything is dropped, history always starts at a user message. An answer without its question is confusing, and some APIs reject it.

`estimate_tokens` is a rough rule for English. Pass your model's tokenizer as `count_tokens`, and leave some headroom, because chat formats add a few tokens per message that aren't counted here.

## Example

```python
memory = ConversationMemory(budget=50, system_prompt="Be helpful.")
memory.add("user", "What is RAG?")
memory.context()
# [Message("system", "Be helpful."), Message("user", "What is RAG?")]
```

## Complexity

For the m messages that fit in the budget:

| Version | Time | Extra space |
|---|---|---|
| `trim_messages` | Recounts about m messages on every call | O(m) |
| `ConversationMemory.add` | O(1) amortized, plus counting the new message | O(m) |

## Edge cases

- A message too large for the budget raises `ValueError` and leaves the memory unchanged.
- A system prompt that fills the budget raises `ValueError` at construction.
- A summary over its limit is cut to fit.
- A long answer can push out its own question. History is then empty until the next user message.

## Interview follow-ups

1. **What is wrong with dropping the oldest messages?** Early facts, such as the user's name, disappear. Summaries or retrieval over past messages help.
2. **How does this affect prompt caching?** Dropping from the front changes the prefix and invalidates the cache. Dropping a larger block less often keeps it useful.
3. **How should tool calls be handled?** Keep a call and its result together, since many APIs reject one without the other. Starting at a user message ensures this.
4. **How would you add long-term memory?** Extract facts, store them outside the context, and retrieve the relevant ones each turn.
