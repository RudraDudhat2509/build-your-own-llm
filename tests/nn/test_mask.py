import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.attention import attention
from tinyllm.nn.mask import causal_mask

# the worked example from the lesson: the, cat, sat
SENTENCE = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
CAUSAL_WEIGHTS = [[1.0, 0.0, 0.0], [0.33, 0.67, 0.0], [0.248, 0.248, 0.503]]
CAUSAL_OUT = [[1.0, 0.0], [0.33, 0.67], [0.752, 0.752]]


def test_causal_mask_three_words():
    want = [[True, False, False], [True, True, False], [True, True, True]]
    assert np.array_equal(causal_mask(3), want)


def test_causal_mask_is_bool_and_square():
    m = causal_mask(5)
    assert m.dtype == bool and m.shape == (5, 5)


def test_causal_mask_one_word_can_see_itself():
    assert np.array_equal(causal_mask(1), [[True]])


def test_causal_mask_zero_words_raises():
    with pytest.raises(ValueError):
        causal_mask(0)


def test_masked_attention_lesson_weights_and_output():
    t = Tensor(SENTENCE)
    out, weights = attention(t, t, t, mask=causal_mask(3))
    np.testing.assert_allclose(weights.data, CAUSAL_WEIGHTS, atol=1e-2)
    np.testing.assert_allclose(out.data, CAUSAL_OUT, atol=1e-2)


def test_masked_attention_blocked_weights_are_exactly_zero():
    rng = np.random.default_rng(0)
    q, k, v = (Tensor(rng.normal(size=(6, 4))) for _ in range(3))
    _, weights = attention(q, k, v, mask=causal_mask(6))
    assert np.all(weights.data[np.triu_indices(6, k=1)] == 0.0)


def test_masked_attention_rows_still_add_to_one():
    rng = np.random.default_rng(1)
    q, k, v = (Tensor(rng.normal(size=(6, 4))) for _ in range(3))
    _, weights = attention(q, k, v, mask=causal_mask(6))
    np.testing.assert_allclose(weights.data.sum(axis=-1), np.ones(6), atol=1e-9)


def test_masked_attention_first_word_only_sees_itself():
    rng = np.random.default_rng(2)
    q, k, v = (Tensor(rng.normal(size=(4, 3))) for _ in range(3))
    out, _ = attention(q, k, v, mask=causal_mask(4))
    np.testing.assert_allclose(out.data[0], v.data[0], atol=1e-9)


def test_masked_attention_future_words_do_not_change_the_past():
    rng = np.random.default_rng(3)
    q, k, v = (rng.normal(size=(5, 4)) for _ in range(3))
    first, _ = attention(Tensor(q), Tensor(k), Tensor(v), mask=causal_mask(5))
    k2, v2 = k.copy(), v.copy()
    k2[3:] = rng.normal(size=(2, 4))  # rewrite the last two words
    v2[3:] = rng.normal(size=(2, 4))
    second, _ = attention(Tensor(q), Tensor(k2), Tensor(v2), mask=causal_mask(5))
    np.testing.assert_allclose(first.data[:3], second.data[:3], atol=1e-9)
    assert not np.allclose(first.data[3:], second.data[3:])


def test_masked_attention_mask_is_shared_across_a_batch():
    rng = np.random.default_rng(4)
    q, k, v = (Tensor(rng.normal(size=(2, 3, 5, 4))) for _ in range(3))
    _, weights = attention(q, k, v, mask=causal_mask(5))
    assert weights.shape == (2, 3, 5, 5)
    assert np.all(weights.data[..., np.triu_indices(5, k=1)[0], np.triu_indices(5, k=1)[1]] == 0.0)


def test_masked_attention_no_mask_is_unchanged():
    rng = np.random.default_rng(5)
    q, k, v = (Tensor(rng.normal(size=(4, 3))) for _ in range(3))
    a, wa = attention(q, k, v)
    b, wb = attention(q, k, v, mask=None)
    assert np.array_equal(wa.data, wb.data) and np.array_equal(a.data, b.data)


def test_masked_attention_a_row_that_blocks_everything_raises():
    t = Tensor(np.ones((3, 2)))
    mask = np.array([[True, False, False], [False, False, False], [True, True, True]])
    with pytest.raises(ValueError):
        attention(t, t, t, mask=mask)


def test_masked_attention_blame_matches_measured_slopes():
    rng = np.random.default_rng(6)
    q, k, v = (Tensor(rng.normal(size=(2, 4, 3))) for _ in range(3))
    mix = rng.normal(size=(2, 4, 3))
    err = gradcheck(
        lambda q, k, v: (attention(q, k, v, mask=causal_mask(4))[0] * mix).sum(), [q, k, v]
    )
    assert err < 1e-5
