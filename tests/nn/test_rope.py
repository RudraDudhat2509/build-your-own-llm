import numpy as np
import pytest

from tinyllm.nn.rope import rope_angles

# the worked example from the lesson: 4 words, 4 numbers per word (so 2 pairs)
COS = [[1.0, 1.0], [0.540, 1.0], [-0.416, 1.0], [-0.990, 1.0]]
SIN = [[0.0, 0.0], [0.841, 0.010], [0.909, 0.020], [0.141, 0.030]]


def reference(n, d, base=10000.0):
    freq = base ** (-np.arange(0, d, 2) / d)
    ang = np.arange(n)[:, None] * freq[None, :]
    return np.cos(ang), np.sin(ang)


def test_rope_angles_lesson_numbers():
    cos, sin = rope_angles(4, 4)
    np.testing.assert_allclose(cos, COS, atol=1e-3)
    np.testing.assert_allclose(sin, SIN, atol=1e-3)


def test_rope_angles_shapes_and_float():
    cos, sin = rope_angles(7, 16)
    assert cos.shape == (7, 8) and sin.shape == (7, 8)
    assert cos.dtype.kind == "f" and sin.dtype.kind == "f"


def test_rope_angles_word_zero_is_not_turned():
    cos, sin = rope_angles(5, 8)
    assert np.array_equal(cos[0], np.ones(4)) and np.array_equal(sin[0], np.zeros(4))


def test_rope_angles_first_pair_turns_one_radian_per_word():
    cos, sin = rope_angles(6, 8)
    np.testing.assert_allclose(cos[:, 0], np.cos(np.arange(6)), atol=1e-12)
    np.testing.assert_allclose(sin[:, 0], np.sin(np.arange(6)), atol=1e-12)


def test_rope_angles_later_pairs_turn_slower():
    cos, sin = rope_angles(3, 8)
    angles = np.arctan2(sin[1], cos[1])  # angles of word 1, one per pair
    assert np.all(np.diff(angles) < 0)


def test_rope_angles_matches_the_formula_on_bigger_sizes():
    for n, d in [(1, 2), (10, 6), (32, 64)]:
        cos, sin = rope_angles(n, d)
        want_cos, want_sin = reference(n, d)
        np.testing.assert_allclose(cos, want_cos, atol=1e-12)
        np.testing.assert_allclose(sin, want_sin, atol=1e-12)


def test_rope_angles_base_changes_the_slow_pairs():
    cos, _ = rope_angles(3, 4, base=100.0)
    np.testing.assert_allclose(cos[1, 1], np.cos(0.1), atol=1e-12)


def test_rope_angles_odd_head_dim_raises():
    with pytest.raises(ValueError):
        rope_angles(4, 5)


def test_rope_angles_no_words_raises():
    with pytest.raises(ValueError):
        rope_angles(0, 4)


# ---- apply_rope ----
from tinyllm.engine.gradcheck import gradcheck  # noqa: E402
from tinyllm.engine.tensor import Tensor  # noqa: E402
from tinyllm.nn.rope import apply_rope  # noqa: E402


def turn_reference(x, cos, sin):
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)


def test_apply_rope_lesson_numbers():
    cos, sin = rope_angles(3, 4)
    x = Tensor([[1.0, 0.0, 0.0, 1.0]] * 3)  # the same word three times
    want = [[1, 0, 0, 1], [0.540, -0.010, 0.841, 1.0], [-0.416, -0.020, 0.909, 1.0]]
    np.testing.assert_allclose(apply_rope(x, cos, sin).data, want, atol=1e-3)


def test_apply_rope_is_a_tensor_with_the_same_shape():
    cos, sin = rope_angles(5, 8)
    out = apply_rope(Tensor(np.ones((2, 3, 5, 8))), cos, sin)
    assert isinstance(out, Tensor) and out.shape == (2, 3, 5, 8)


def test_apply_rope_word_zero_is_not_turned():
    cos, sin = rope_angles(4, 6)
    x = np.random.default_rng(0).normal(size=(4, 6))
    np.testing.assert_allclose(apply_rope(Tensor(x), cos, sin).data[0], x[0], atol=1e-12)


def test_apply_rope_matches_plain_numpy():
    cos, sin = rope_angles(7, 8)
    x = np.random.default_rng(1).normal(size=(2, 3, 7, 8))
    np.testing.assert_allclose(
        apply_rope(Tensor(x), cos, sin).data, turn_reference(x, cos, sin), atol=1e-12
    )


def test_apply_rope_keeps_every_words_length():
    cos, sin = rope_angles(6, 8)
    x = np.random.default_rng(2).normal(size=(6, 8))
    out = apply_rope(Tensor(x), cos, sin).data
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-9)


def test_apply_rope_score_depends_only_on_distance():
    cos, sin = rope_angles(12, 4)
    rng = np.random.default_rng(3)
    q = np.tile(rng.normal(size=4), (12, 1))  # the same question at every position
    k = np.tile(rng.normal(size=4), (12, 1))
    rq = apply_rope(Tensor(q), cos, sin).data
    rk = apply_rope(Tensor(k), cos, sin).data
    scores = [rq[p] @ rk[r] for p, r in [(3, 1), (7, 5), (11, 9)]]
    np.testing.assert_allclose(scores, [scores[0]] * 3, atol=1e-9)
    assert not np.isclose(scores[0], q[0] @ k[0])


def test_apply_rope_wrong_number_of_words_raises():
    cos, sin = rope_angles(4, 4)
    with pytest.raises(ValueError):
        apply_rope(Tensor(np.ones((5, 4))), cos, sin)


def test_apply_rope_wrong_head_dim_raises():
    cos, sin = rope_angles(4, 4)
    with pytest.raises(ValueError):
        apply_rope(Tensor(np.ones((4, 8))), cos, sin)


def test_apply_rope_odd_head_dim_raises():
    cos, sin = rope_angles(4, 4)
    with pytest.raises(ValueError):
        apply_rope(Tensor(np.ones((4, 5))), cos, sin)


def test_apply_rope_blame_matches_measured_slopes():
    cos, sin = rope_angles(4, 6)
    x = Tensor(np.random.default_rng(4).normal(size=(2, 4, 6)))
    mix = np.random.default_rng(5).normal(size=(2, 4, 6))
    assert gradcheck(lambda x: (apply_rope(x, cos, sin) * mix).sum(), [x]) < 1e-5


def test_apply_rope_tables_with_too_few_pairs_raises():
    cos, sin = rope_angles(4, 2)  # one pair, but x below needs four
    with pytest.raises(ValueError):
        apply_rope(Tensor(np.ones((4, 8))), cos, sin)
