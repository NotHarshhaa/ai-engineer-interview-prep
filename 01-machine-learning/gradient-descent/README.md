# 02. Gradient Descent from Scratch

## Problem statement

Implement gradient descent for any differentiable function, then use it to fit a linear regression without an ML library.

## Concept

The gradient points in the direction of steepest increase, so stepping against it reduces the function:

`θ ← θ - η · ∇f(θ)`

For linear regression with mean squared error, `∂L/∂w = (2/n) · Xᵀ(Xw + b - y)` and `∂L/∂b = (2/n) · Σ(Xw + b - y)`.

## Approach

- **From scratch** (`gradient_descent`, `fit_linear_regression`): full-batch updates with explicit loops, stopping once the gradient is close to zero.
- **Optimized** (`fit_linear_regression_sgd`): vectorized mini-batches with momentum, which smooths the noise between batches.

## Example

```python
fit_linear_regression([[0], [1], [2], [3]], [1, 3, 5, 7])  # ≈ ([2.0], 1.0)
```

## Complexity

For n samples, d features, T iterations or epochs, and batch size B:

| Version | Time | Extra space |
|---|---|---|
| Full batch | O(T·n·d) | O(d) |
| Mini-batch | O(T·n·d), with n/B updates per epoch | O(n·d) for the copy with a bias column |

## Edge cases

- Empty data, or `x` and `y` of different lengths, raise `ValueError`.
- A learning rate that is too large raises `ArithmeticError` instead of returning NaN.
- Starting at the minimum returns immediately.

## Interview follow-ups

1. **How do you choose the learning rate?** Too small is slow and too large diverges. Sweep on a log scale, then use a schedule such as warmup with cosine decay.
2. **Why scale the features?** Features on different scales stretch the loss surface, so one learning rate can't suit every direction.
3. **What does Adam add?** A per-parameter step size, from running averages of the gradient and its square.
4. **Is the solution a global minimum?** For linear regression, yes, because MSE is convex. For neural networks there is no such guarantee.
