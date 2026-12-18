# 09. Self-Attention Mechanism

## Problem statement

Implement scaled dot-product self-attention, then extend it to multiple heads with an optional causal mask.

## Concept

`Attention(Q, K, V) = softmax(QKᵀ / √dₖ) · V`

Each token's query is compared with every token's key, and the resulting weights mix the values. Dividing by `√dₖ` keeps scores from growing with the dimension, which would saturate softmax and shrink its gradients. A causal mask stops a token from seeing later ones, which is what makes next-token training possible.

## Approach

- **From scratch** (`self_attention`): one head with plain loops.
- **Optimized** (`scaled_dot_product_attention`, `MultiHeadSelfAttention`): batched matrix products. Splitting into heads is a reshape, so all heads run at once.

This is the forward pass only; there is no training. The tests check the result against PyTorch when it is installed.

## Example

```python
x = np.random.default_rng(0).normal(size=(2, 5, 16))        # batch, sequence, d_model
output, weights = MultiHeadSelfAttention(16, 4)(x, causal=True)
output.shape   # (2, 5, 16)
weights.shape  # (2, 4, 5, 5)
```

## Complexity

For sequence length n and model width d: O(n²·d + n·d²) time, and O(n²·h + n·d) space with h heads.

## Edge cases

- `d_model` not divisible by `num_heads` raises `ValueError`.
- A mask that hides every position would give NaN, so it raises `ValueError`.
- With one token, the only weight is 1.0.

## Interview follow-ups

1. **Why several heads?** Each can learn a different relationship, at about the cost of one full-width head.
2. **What is a KV cache?** Keys and values of earlier tokens don't change during generation, so storing them avoids recomputing the whole prefix for each new token.
3. **Why does attention need positional information?** Without a mask, shuffling the input just shuffles the output. RoPE or position embeddings supply the order.
4. **How is the n² cost reduced?** FlashAttention keeps exact attention but avoids storing the n² matrix. Sliding-window attention reduces the computation itself.
