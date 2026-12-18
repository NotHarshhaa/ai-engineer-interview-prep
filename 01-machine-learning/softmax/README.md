# 03. Softmax Without Libraries

## Problem statement

Convert a list of real-valued scores (logits) into a probability distribution, without overflowing on large inputs.

## Concept

`softmax(x)ᵢ = exp(xᵢ / T) / Σⱼ exp(xⱼ / T)`

Adding a constant to every logit leaves the result unchanged. Subtracting the maximum therefore gives the same answer while keeping every exponent at or below 0.

## Approach

- **From scratch** (`softmax`): shift by the maximum, exponentiate, then normalize.
- **Optimized** (`softmax_batch`): the same steps along any axis of a NumPy array.
- **Log space** (`log_softmax`): what a cross-entropy loss should use.

## Example

```python
softmax([2.0, 1.0, 0.1])   # [0.6590, 0.2424, 0.0986]
softmax([1000.0, 1001.0])  # [0.2689, 0.7311]; the naive version overflows
```

## Complexity

O(n) time and O(n) space, where n is the number of logits.

## Edge cases

- Empty input raises `ValueError`.
- A temperature of zero or less raises `ValueError`. Use argmax for greedy decoding.
- Very large logits don't overflow.

## Interview follow-ups

1. **What does temperature do in an LLM?** It controls randomness: T → 0 approaches argmax and T → ∞ approaches a uniform distribution.
2. **Why combine softmax and cross-entropy in one function?** It is more stable, and the gradient simplifies to `probabilities - one_hot(target)`.
3. **When would you use sigmoid instead?** For multi-label classification, where the classes aren't mutually exclusive.
