"""Softmax: numerically stable in pure Python, then batched in NumPy."""

import math
from collections.abc import Sequence

import numpy as np


def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Turn logits into probabilities that sum to 1.

    A temperature below 1 sharpens the distribution and one above 1 flattens it.
    """
    if not logits:
        raise ValueError("logits must not be empty")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    # Subtracting the maximum makes the largest exponent 0, so exp() can't overflow.
    largest = max(logits)
    exps = [math.exp((value - largest) / temperature) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


def softmax_batch(logits: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    """Vectorized softmax along ``axis`` of an array of any shape."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = np.asarray(logits, dtype=float)
    exps = np.exp((logits - logits.max(axis=axis, keepdims=True)) / temperature)
    return exps / exps.sum(axis=axis, keepdims=True)


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return log(softmax(x)) without ever taking the log of an underflowed zero."""
    logits = np.asarray(logits, dtype=float)
    shifted = logits - logits.max(axis=axis, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))


if __name__ == "__main__":
    logits = [2.0, 1.0, 0.1]
    for temperature in (0.5, 1.0, 2.0):
        print(f"T={temperature}:", [round(p, 4) for p in softmax(logits, temperature)])
    print("large logits:", [round(p, 4) for p in softmax([1000.0, 1001.0])])
