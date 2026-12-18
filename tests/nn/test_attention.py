import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.attention import attention

# the worked example from the lesson: the, cat, sat. q, k and v are all the same table
SENTENCE = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
WEIGHTS = [[0.401, 0.198, 0.401], [0.198, 0.401, 0.401], [0.248, 0.248, 0.503]]
OUT = [[0.802, 0.599], [0.599, 0.802], [0.752, 0.752]]


def reference(q, k, v):
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    w = e / e.sum(axis=-1, keepdims=True)
    return w @ v, w


def test_attention_lesson_weights():
    t = Tensor(SENTENCE)
    _, weights = attention(t, t, t)
    np.testing.assert_allclose(weights.data, WEIGHTS, atol=1e-3)


def test_attention_lesson_output():
    t = Tensor(SENTENCE)
    out, _ = attention(t, t, t)
    np.testing.assert_allclose(out.data, OUT, atol=1e-3)


def test_attention_returns_tensors():
    t = Tensor(SENTENCE)
    out, weights = attention(t, t, t)
    assert isinstance(out, Tensor) and isinstance(weights, Tensor)


def test_attention_every_row_of_weights_adds_to_one():
    rng = np.random.default_rng(0)
    q, k, v = (Tensor(rng.normal(size=(5, 4))) for _ in range(3))
    _, weights = attention(q, k, v)
    np.testing.assert_allclose(weights.data.sum(axis=-1), np.ones(5), atol=1e-9)


def test_attention_matches_plain_numpy_with_many_numbers():
    rng = np.random.default_rng(1)
    q, k, v = (rng.normal(size=(6, 64)) for _ in range(3))
    out, weights = attention(Tensor(q), Tensor(k), Tensor(v))
    want_out, want_w = reference(q, k, v)
    np.testing.assert_allclose(weights.data, want_w, atol=1e-9)
    np.testing.assert_allclose(out.data, want_out, atol=1e-9)


def test_attention_batch_shape():
    rng = np.random.default_rng(2)
    q, k, v = (Tensor(rng.normal(size=(2, 3, 4))) for _ in range(3))
    out, weights = attention(q, k, v)
    assert out.shape == (2, 3, 4) and weights.shape == (2, 3, 3)


def test_attention_four_axes_like_batch_and_heads():
    rng = np.random.default_rng(3)
    q, k, v = (rng.normal(size=(2, 3, 5, 4)) for _ in range(3))
    out, weights = attention(Tensor(q), Tensor(k), Tensor(v))
    want_out, want_w = reference(q, k, v)
    np.testing.assert_allclose(out.data, want_out, atol=1e-9)
    np.testing.assert_allclose(weights.data, want_w, atol=1e-9)


def test_attention_value_size_can_differ_and_so_can_word_counts():
    rng = np.random.default_rng(4)
    q = Tensor(rng.normal(size=(2, 3, 4)))  # 3 questions
    k = Tensor(rng.normal(size=(2, 5, 4)))  # 5 labels
    v = Tensor(rng.normal(size=(2, 5, 7)))  # 5 contents, 7 numbers each
    out, weights = attention(q, k, v)
    assert out.shape == (2, 3, 7) and weights.shape == (2, 3, 5)


def test_attention_q_and_k_must_have_the_same_d():
    with pytest.raises(ValueError):
        attention(Tensor(np.ones((3, 4))), Tensor(np.ones((3, 5))), Tensor(np.ones((3, 5))))


def test_attention_k_and_v_must_have_the_same_word_count():
    with pytest.raises(ValueError):
        attention(Tensor(np.ones((3, 4))), Tensor(np.ones((3, 4))), Tensor(np.ones((2, 4))))


def test_attention_blame_matches_measured_slopes():
    rng = np.random.default_rng(5)
    q, k, v = (Tensor(rng.normal(size=(2, 3, 4))) for _ in range(3))
    mix = rng.normal(size=(2, 3, 4))
    err = gradcheck(lambda q, k, v: (attention(q, k, v)[0] * mix).sum(), [q, k, v])
    assert err < 1e-5
