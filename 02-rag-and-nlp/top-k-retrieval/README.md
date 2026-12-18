# 05. Top-K Similar Documents

## Problem statement

Given a query vector and a set of document vectors, return the k most similar documents, best first.

## Concept

This is exact nearest-neighbour search by cosine similarity. Sorting every score is wasted work when k is much smaller than n.

## Approach

- **From scratch** (`top_k`): keep a min-heap of the best k seen so far. Its root is the weakest of them, so most documents are rejected with one comparison.
- **Optimized** (`VectorIndex`): normalize the corpus once, score with a matrix product, and use `np.argpartition` to find the cut-off without a full sort.

Both break exact ties by the lower index, so results are reproducible.

## Example

```python
top_k([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], k=2)
# ≈ [(0, 1.0), (2, 0.9939)]
```

## Complexity

| Version | Time per query | Extra space |
|---|---|---|
| Full sort | O(n·d + n log n) | O(n) |
| Heap | O(n·d + n log k) | O(k) |
| NumPy partition | O(n·d + n + k log k) | O(n), plus O(n·d) for the index |

## Edge cases

- `k` larger than the corpus returns every document, and an empty corpus returns `[]`.
- `k < 1` and mismatched dimensions raise `ValueError`.
- Zero vectors score 0.0.

## Interview follow-ups

1. **When is the heap better than NumPy?** When documents arrive as a stream or don't fit in memory.
2. **How does this scale to millions of documents?** With approximate indexes: HNSW (graph), IVF (clusters) or product quantization (compression).
3. **How do you combine results from several shards?** Take the top k from each shard, then the top k of the merged lists.
