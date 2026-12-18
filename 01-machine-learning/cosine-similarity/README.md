# 01. Cosine Similarity from Scratch

## Problem statement

Given two vectors of equal length, return the cosine of the angle between them. Then compute it for every pair of rows in two matrices.

## Concept

`cos(a, b) = (a · b) / (‖a‖ ‖b‖)`

The result is in `[-1, 1]`: 1 means the same direction, 0 orthogonal, -1 opposite. Magnitude cancels out, which is why it suits text embeddings, where direction carries the meaning.

## Approach

- **From scratch** (`cosine_similarity`): accumulate the dot product and both squared norms in one pass.
- **Optimized** (`cosine_similarity_matrix`): normalize every row, after which cosine similarity is just a matrix product.

## Example

```python
cosine_similarity([1, 2, 3], [2, 4, 6])  # 1.0
cosine_similarity([1, 0], [0, 1])        # 0.0
```

## Complexity

| Version | Time | Extra space |
|---|---|---|
| One pair | O(d) | O(1) |
| n × m pairs | O(n·m·d) | O((n + m)·d + n·m) |

## Edge cases

- Different lengths or empty vectors raise `ValueError`.
- A zero vector returns 0.0 instead of dividing by zero.
- Results are clamped to `[-1, 1]` to absorb rounding error.

## Interview follow-ups

1. **When do cosine, dot product and Euclidean distance give the same ranking?** When all vectors are unit length: `‖a - b‖² = 2 - 2·cos(a, b)`.
2. **How would you speed up repeated queries?** Normalize the corpus once at index time, so each query is only a dot product.
3. **What if there are 100 million vectors?** Use approximate search such as HNSW or IVF and accept slightly lower recall.
