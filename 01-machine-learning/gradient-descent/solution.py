"""Gradient descent: a generic optimizer, then linear regression in two versions."""

import math
from collections.abc import Callable, Sequence

import numpy as np


def gradient_descent(
    gradient: Callable[[list[float]], Sequence[float]],
    start: Sequence[float],
    learning_rate: float = 0.1,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
) -> list[float]:
    """Minimize a function given its gradient.

    Stops when the gradient norm falls below ``tolerance`` or after ``max_iterations``.
    """
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    params = [float(p) for p in start]
    for _ in range(max_iterations):
        grad = gradient(params)
        norm = math.hypot(*grad)
        if not math.isfinite(norm):
            raise ArithmeticError("diverged: try a smaller learning_rate")
        if norm < tolerance:
            break
        params = [p - learning_rate * g for p, g in zip(params, grad)]
    return params


def fit_linear_regression(
    x: Sequence[Sequence[float]],
    y: Sequence[float],
    learning_rate: float = 0.05,
    max_iterations: int = 10_000,
    tolerance: float = 1e-8,
) -> tuple[list[float], float]:
    """Fit ``y = x · weights + bias`` by full-batch gradient descent on the MSE."""
    if not x or len(x) != len(y):
        raise ValueError("x and y must be non-empty and have the same length")
    n_samples, n_features = len(x), len(x[0])

    def mse_gradient(params: list[float]) -> list[float]:
        *weights, bias = params
        grad = [0.0] * (n_features + 1)
        for row, target in zip(x, y):
            error = sum(w * v for w, v in zip(weights, row)) + bias - target
            for j, value in enumerate(row):
                grad[j] += error * value
            grad[-1] += error
        return [2 * g / n_samples for g in grad]

    *weights, bias = gradient_descent(
        mse_gradient, [0.0] * (n_features + 1), learning_rate, max_iterations, tolerance
    )
    return weights, bias


def fit_linear_regression_sgd(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.01,
    epochs: int = 200,
    batch_size: int = 32,
    momentum: float = 0.9,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Same model, fitted with vectorized mini-batch gradient descent and momentum."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or len(x) == 0 or len(x) != len(y):
        raise ValueError("x must be a non-empty 2D array with one row per target")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    features = np.column_stack([x, np.ones(len(x))])  # the last column is the bias
    params = np.zeros(features.shape[1])
    velocity = np.zeros_like(params)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            error = features[batch] @ params - y[batch]
            grad = 2 * features[batch].T @ error / len(batch)
            velocity = momentum * velocity - learning_rate * grad
            params = params + velocity
    if not np.isfinite(params).all():
        raise ArithmeticError("diverged: try a smaller learning_rate")
    return params[:-1], float(params[-1])


if __name__ == "__main__":
    # f(x, y) = (x - 3)^2 + (y + 1)^2 has its minimum at (3, -1).
    minimum = gradient_descent(lambda p: [2 * (p[0] - 3), 2 * (p[1] + 1)], [0, 0])
    print("minimum:", [round(v, 4) for v in minimum])

    weights, bias = fit_linear_regression([[0], [1], [2], [3]], [1, 3, 5, 7])
    print(f"y = {weights[0]:.4f}x + {bias:.4f}")
