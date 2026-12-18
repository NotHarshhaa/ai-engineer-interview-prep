"""Cosine similarity: pure Python, then a vectorized NumPy version."""

import math
from collections.abc import Sequence

import numpy as np


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the cosine of the angle between ``a`` and ``b``.

    A zero vector has no direction, so its similarity to anything is defined as 0.0.
    """
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")
    if len(a) == 0:
        raise ValueError("vectors must not be empty")

    dot = norm_a_sq = norm_b_sq = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a_sq += x * x
        norm_b_sq += y * y

    if norm_a_sq == 0 or norm_b_sq == 0:
        return 0.0
    similarity = dot / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))
    # Rounding can push the result just outside [-1, 1], which breaks math.acos.
    return max(-1.0, min(1.0, similarity))


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the (n, m) similarities between the rows of ``a`` (n, d) and ``b`` (m, d)."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"dimension mismatch: {a.shape[1]} != {b.shape[1]}")
    return np.clip(_normalize_rows(a) @ _normalize_rows(b).T, -1.0, 1.0)


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


if __name__ == "__main__":
    print(f"parallel:   {cosine_similarity([1, 2, 3], [2, 4, 6]):.4f}")
    print(f"orthogonal: {cosine_similarity([1, 0], [0, 1]):.4f}")
    print(f"opposite:   {cosine_similarity([1, 2], [-1, -2]):.4f}")
    print(cosine_similarity_matrix([[1, 0], [1, 1]], [[1, 0], [0, 1]]).round(4))
