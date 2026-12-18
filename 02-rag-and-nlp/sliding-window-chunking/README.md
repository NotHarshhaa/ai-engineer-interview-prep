# 07. Sliding-Window Text Chunking

## Problem statement

Split a long text into fixed-size chunks, where each chunk repeats the last few tokens of the one before.

## Concept

Embedding models have an input limit, and a vector for a very long text is too vague to retrieve well. Overlap means a sentence cut at a boundary is more likely to appear whole in at least one chunk.

## Approach

- **From scratch** (`chunk_tokens`): step forward by `chunk_size - overlap` and slice.
- **Optimized** (`stream_chunks`): a generator that keeps only the current window, for input too large to load.
- **Convenience** (`chunk_text`): chunks by words. For exact model limits, pass token ids from the model's tokenizer to `chunk_tokens`.

## Example

```python
chunk_tokens([1, 2, 3, 4, 5, 6, 7], chunk_size=4, overlap=2)
# [[1, 2, 3, 4], [3, 4, 5, 6], [5, 6, 7]]
```

## Complexity

With n tokens, chunk size c and overlap o, there are about `n / (c - o)` chunks.

| Version | Time | Extra space |
|---|---|---|
| `chunk_tokens` | O(n·c / (c - o)) | The same, for the output |
| `stream_chunks` | O(n·c / (c - o)) | O(c) |

## Edge cases

- Empty input returns no chunks, and input shorter than one chunk returns one.
- `overlap >= chunk_size` raises `ValueError`, since the window would never advance.
- There is never a final chunk made up only of overlap.

## Interview follow-ups

1. **How much overlap should you use?** 10–20% is a common starting point. More overlap costs storage and returns near-identical results.
2. **What are the alternatives?** Splitting on sentences, headings or semantic shifts, or retrieving small chunks but passing their larger parent to the LLM.
3. **Why count tokens rather than characters?** Model limits are in tokens, and characters per token varies by language and content.
