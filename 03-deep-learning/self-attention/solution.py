"""Self-attention: one head in pure Python, then batched multi-head attention in NumPy."""

import math

import numpy as np

Matrix = list[list[float]]


def self_attention(q: Matrix, k: Matrix, v: Matrix, causal: bool = False) -> tuple[Matrix, Matrix]:
    """Single-head scaled dot-product attention. Returns ``(output, weights)``."""
    if not q or not k or len(k) != len(v) or len(q[0]) != len(k[0]):
        raise ValueError("q and k need the same width, and k and v the same length")
    scale = math.sqrt(len(k[0]))
    output, weights = [], []
    for i, query in enumerate(q):
        # With a causal mask, position i may only look at positions 0..i.
        visible = min(i + 1, len(k)) if causal else len(k)
        scores = [sum(a * b for a, b in zip(query, k[j])) / scale for j in range(visible)]
        largest = max(scores)
        exps = [math.exp(score - largest) for score in scores]
        total = sum(exps)
        row = [e / total for e in exps] + [0.0] * (len(k) - visible)
        weights.append(row)
        output.append([sum(w * v[j][c] for j, w in enumerate(row)) for c in range(len(v[0]))])
    return output, weights


def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Batched attention over the last two axes. ``mask`` is True where attention is allowed."""
    scores = q @ k.swapaxes(-1, -2) / math.sqrt(k.shape[-1])
    if mask is not None:
        if not np.broadcast_to(mask, scores.shape).any(axis=-1).all():
            raise ValueError("mask leaves a position with nothing to attend to")
        scores = np.where(mask, scores, -np.inf)
    exps = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = exps / exps.sum(axis=-1, keepdims=True)
    return weights @ v, weights


def causal_mask(length: int) -> np.ndarray:
    """Lower-triangular mask: each position sees itself and everything before it."""
    return np.tril(np.ones((length, length), dtype=bool))


class MultiHeadSelfAttention:
    """Multi-head self-attention (forward pass only) with randomly initialized weights."""

    def __init__(self, d_model: int, num_heads: int, seed: int = 0) -> None:
        if d_model < 1 or num_heads < 1 or d_model % num_heads:
            raise ValueError("d_model must be a positive multiple of num_heads")
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        rng = np.random.default_rng(seed)
        limit = math.sqrt(3 / d_model)  # Xavier uniform for a square matrix
        self.w_q, self.w_k, self.w_v, self.w_o = rng.uniform(
            -limit, limit, size=(4, d_model, d_model)
        )

    def __call__(self, x: np.ndarray, causal: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Map ``(batch, seq, d_model)`` to the same shape, plus weights per head."""
        batch, length, d_model = x.shape
        q, k, v = (self._split_heads(x @ w) for w in (self.w_q, self.w_k, self.w_v))
        mask = causal_mask(length) if causal else None
        attended, weights = scaled_dot_product_attention(q, k, v, mask)
        merged = attended.swapaxes(1, 2).reshape(batch, length, d_model)
        return merged @ self.w_o, weights

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        """(batch, seq, d_model) -> (batch, heads, seq, d_head)"""
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.num_heads, self.d_head).swapaxes(1, 2)


if __name__ == "__main__":
    tokens = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    _, weights = self_attention(tokens, tokens, tokens, causal=True)
    print("causal weights:")
    for row in weights:
        print(" ", [round(w, 3) for w in row])

    x = np.random.default_rng(0).normal(size=(2, 5, 16))
    output, weights = MultiHeadSelfAttention(d_model=16, num_heads=4)(x, causal=True)
    print("multi-head output:", output.shape, "weights:", weights.shape)
