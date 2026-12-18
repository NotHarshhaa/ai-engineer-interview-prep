import numpy as np
import pytest
from helpers import load_solution

attention = load_solution("03-deep-learning/self-attention")


@pytest.mark.parametrize("causal", [False, True])
def test_pure_python_matches_numpy(causal):
    rng = np.random.default_rng(0)
    q, k, v = rng.normal(size=(3, 5, 4))
    mask = attention.causal_mask(5) if causal else None
    expected = attention.scaled_dot_product_attention(q, k, v, mask)
    actual = attention.self_attention(q.tolist(), k.tolist(), v.tolist(), causal)
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e)


def test_weights_sum_to_one_and_respect_causal_mask():
    x = np.random.default_rng(0).normal(size=(2, 5, 16))
    output, weights = attention.MultiHeadSelfAttention(16, 4)(x, causal=True)
    assert output.shape == (2, 5, 16)
    assert weights.shape == (2, 4, 5, 5)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0)
    assert not np.triu(weights, k=1).any()


def test_causal_output_ignores_later_tokens():
    layer = attention.MultiHeadSelfAttention(8, 2)
    x = np.random.default_rng(0).normal(size=(1, 4, 8))
    changed = x.copy()
    changed[:, -1] += 100
    np.testing.assert_allclose(
        layer(x, causal=True)[0][:, :-1], layer(changed, causal=True)[0][:, :-1]
    )
    assert not np.allclose(layer(x)[0][:, :-1], layer(changed)[0][:, :-1])


def test_single_token_attends_to_itself():
    _, weights = attention.self_attention([[1.0, 2.0]], [[1.0, 2.0]], [[3.0]])
    assert weights == [[1.0]]


def test_attention_rejects_bad_input():
    with pytest.raises(ValueError):
        attention.MultiHeadSelfAttention(10, 3)
    with pytest.raises(ValueError):
        attention.self_attention([[1.0]], [[1.0, 2.0]], [[1.0]])
    x = np.ones((2, 2))
    with pytest.raises(ValueError):
        attention.scaled_dot_product_attention(x, x, x, np.array([[True, False], [False, False]]))


@pytest.mark.parametrize("causal", [False, True])
def test_multi_head_matches_pytorch(causal):
    torch = pytest.importorskip("torch")
    ours = attention.MultiHeadSelfAttention(16, 4)
    x = np.random.default_rng(0).normal(size=(2, 5, 16))

    theirs = torch.nn.MultiheadAttention(16, 4, bias=False, batch_first=True).double()
    with torch.no_grad():
        # PyTorch stores weights transposed, with Q, K and V stacked.
        stacked = np.concatenate([ours.w_q.T, ours.w_k.T, ours.w_v.T])
        theirs.in_proj_weight.copy_(torch.from_numpy(stacked))
        theirs.out_proj.weight.copy_(torch.from_numpy(ours.w_o.T.copy()))
        # PyTorch's boolean mask means the opposite: True is blocked.
        mask = torch.from_numpy(~attention.causal_mask(5)) if causal else None
        tensor = torch.from_numpy(x)
        expected, expected_weights = theirs(
            tensor, tensor, tensor, attn_mask=mask, average_attn_weights=False
        )

    output, weights = ours(x, causal=causal)
    np.testing.assert_allclose(output, expected.numpy(), atol=1e-12)
    np.testing.assert_allclose(weights, expected_weights.numpy(), atol=1e-12)
