import numpy as np
import pytest
from helpers import load_solution

cosine = load_solution("01-machine-learning/cosine-similarity")
descent = load_solution("01-machine-learning/gradient-descent")
soft = load_solution("01-machine-learning/softmax")


# Cosine similarity


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1, 2, 3], [2, 4, 6], 1.0),
        ([1, 0], [0, 1], 0.0),
        ([1, 2], [-1, -2], -1.0),
        ([0, 0], [1, 2], 0.0),
    ],
)
def test_cosine_known_values(a, b, expected):
    assert cosine.cosine_similarity(a, b) == pytest.approx(expected)


@pytest.mark.parametrize(("a", "b"), [([1], [1, 2]), ([], [])])
def test_cosine_rejects_bad_shapes(a, b):
    with pytest.raises(ValueError):
        cosine.cosine_similarity(a, b)


def test_cosine_matrix_matches_scalar_version():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(4, 6)), rng.normal(size=(3, 6))
    a[0] = 0
    expected = [[cosine.cosine_similarity(x, y) for y in b] for x in a]
    np.testing.assert_allclose(cosine.cosine_similarity_matrix(a, b), expected, atol=1e-12)


def test_cosine_matrix_matches_sklearn():
    pairwise = pytest.importorskip("sklearn.metrics.pairwise")
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(5, 8)), rng.normal(size=(7, 8))
    np.testing.assert_allclose(
        cosine.cosine_similarity_matrix(a, b), pairwise.cosine_similarity(a, b), atol=1e-12
    )


# Gradient descent


def test_descent_finds_minimum():
    result = descent.gradient_descent(lambda p: [2 * (p[0] - 3), 2 * (p[1] + 1)], [0, 0])
    assert result == pytest.approx([3, -1], abs=1e-6)


def test_descent_reports_divergence():
    with pytest.raises(ArithmeticError):
        descent.gradient_descent(lambda p: [2 * p[0]], [1.0], learning_rate=10)


def test_linear_regression_recovers_line():
    weights, bias = descent.fit_linear_regression([[0], [1], [2], [3]], [1, 3, 5, 7])
    assert weights == pytest.approx([2], abs=1e-4)
    assert bias == pytest.approx(1, abs=1e-4)


def test_sgd_matches_least_squares():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = x @ [1.5, -2.0, 0.5] + 4.0
    weights, bias = descent.fit_linear_regression_sgd(x, y)
    np.testing.assert_allclose(weights, [1.5, -2.0, 0.5], atol=1e-4)
    assert bias == pytest.approx(4.0, abs=1e-4)


def test_linear_regression_rejects_bad_input():
    with pytest.raises(ValueError):
        descent.fit_linear_regression([], [])
    with pytest.raises(ValueError):
        descent.fit_linear_regression_sgd(np.ones((2, 1)), np.ones(3))


# Softmax


def test_softmax_known_values():
    assert soft.softmax([2.0, 1.0, 0.1]) == pytest.approx([0.6590, 0.2424, 0.0986], abs=1e-4)


def test_softmax_is_stable_for_extreme_logits():
    assert soft.softmax([1000.0, 1001.0]) == pytest.approx([0.26894, 0.73106], abs=1e-5)
    assert soft.softmax([-1e6, 0.0]) == pytest.approx([0.0, 1.0])


def test_temperature_controls_sharpness():
    logits = [2.0, 1.0]
    assert soft.softmax(logits, 0.5)[0] > soft.softmax(logits)[0] > soft.softmax(logits, 2)[0]


@pytest.mark.parametrize(("logits", "temperature"), [([], 1.0), ([1.0], 0.0), ([1.0], -1.0)])
def test_softmax_rejects_bad_input(logits, temperature):
    with pytest.raises(ValueError):
        soft.softmax(logits, temperature)


def test_batch_and_log_versions_match():
    logits = np.random.default_rng(0).normal(size=(4, 5))
    expected = [soft.softmax(list(row), 0.7) for row in logits]
    np.testing.assert_allclose(soft.softmax_batch(logits, temperature=0.7), expected)
    np.testing.assert_allclose(np.exp(soft.log_softmax(logits)), soft.softmax_batch(logits))
    np.testing.assert_allclose(soft.softmax_batch(logits, axis=0).sum(axis=0), 1.0)


def test_log_softmax_stays_finite():
    np.testing.assert_allclose(soft.log_softmax([0.0, -2000.0]), [0.0, -2000.0])
