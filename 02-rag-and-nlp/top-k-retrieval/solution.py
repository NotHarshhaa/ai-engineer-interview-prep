"""Top-k similar documents: a bounded heap, then vectorized NumPy selection."""

import heapq
import math
from collections.abc import Sequence

import numpy as np


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")
    norms = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / norms if norms else 0.0


def top_k(
    query: Sequence[float], documents: Sequence[Sequence[float]], k: int
) -> list[tuple[int, float]]:
    """Return the ``k`` best ``(index, score)`` pairs, best first. Ties go to the lower index."""
    if k < 1:
        raise ValueError("k must be at least 1")

    # Min-heap of the best k so far, so heap[0] is always the one to beat.
    heap: list[tuple[float, int]] = []
    for index, document in enumerate(documents):
        entry = (_cosine(query, document), -index)  # -index: the lower index wins a tie
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    return [(-negative_index, score) for score, negative_index in sorted(heap, reverse=True)]


class VectorIndex:
    """Exact cosine search that normalizes the corpus once, up front."""

    def __init__(self, documents: np.ndarray) -> None:
        documents = np.asarray(documents, dtype=float)
        if documents.ndim != 2:
            raise ValueError("documents must be a 2D array")
        norms = np.linalg.norm(documents, axis=1, keepdims=True)
        self._unit = documents / np.where(norms == 0, 1.0, norms)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if k < 1:
            raise ValueError("k must be at least 1")
        query = np.asarray(query, dtype=float)
        if query.shape != (self._unit.shape[1],):
            raise ValueError(f"query must have shape ({self._unit.shape[1]},)")
        if len(self._unit) == 0:
            return []

        scores = self._unit @ (query / (np.linalg.norm(query) or 1.0))
        k = min(k, len(scores))
        # argpartition alone picks arbitrarily among ties at the cut-off, so use it only
        # to find the k-th best score and then sort everything that reaches it.
        cutoff = scores[np.argpartition(-scores, k - 1)[k - 1]]
        candidates = np.flatnonzero(scores >= cutoff)
        best = candidates[np.lexsort((candidates, -scores[candidates]))][:k]
        return [(int(i), float(scores[i])) for i in best]


if __name__ == "__main__":
    corpus = [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.5, 0.5]]
    print("heap: ", [(i, round(s, 4)) for i, s in top_k([1.0, 0.0], corpus, k=2)])
    print("numpy:", [(i, round(s, 4)) for i, s in VectorIndex(corpus).search([1.0, 0.0], k=2)])
