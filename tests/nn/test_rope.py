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
