import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.heads import merge_heads, split_heads

# the worked example from the lesson: 1 sentence, 3 words (the, cat, sat), 4 numbers each
LESSON = np.arange(1.0, 13.0).reshape(1, 3, 4)
HEAD0 = [[1, 2], [5, 6], [9, 10]]
HEAD1 = [[3, 4], [7, 8], [11, 12]]


def test_split_heads_shape():
    out = split_heads(Tensor(np.zeros((2, 5, 12))), 3)
    assert out.shape == (2, 3, 5, 4)


def test_split_heads_lesson_numbers():
    out = split_heads(Tensor(LESSON), 2)
    assert out.shape == (1, 2, 3, 2)
    assert np.array_equal(out.data[0, 0], HEAD0)
    assert np.array_equal(out.data[0, 1], HEAD1)


def test_split_heads_is_a_tensor():
    assert isinstance(split_heads(Tensor(LESSON), 2), Tensor)


def test_split_heads_one_head_just_adds_an_axis():
    out = split_heads(Tensor(LESSON), 1)
    assert out.shape == (1, 1, 3, 4)
    assert np.array_equal(out.data[0, 0], LESSON[0])


def test_split_heads_each_word_stays_in_its_own_place():
    x = np.random.default_rng(0).normal(size=(2, 5, 8))
    out = split_heads(Tensor(x), 4).data
    # batch 1, head 2, word 3 holds numbers 4 and 5 of word 3
    assert np.array_equal(out[1, 2, 3], x[1, 3, 4:6])


def test_split_heads_not_a_multiple_raises():
    with pytest.raises(ValueError):
        split_heads(Tensor(np.zeros((1, 3, 5))), 2)


def test_merge_heads_shape():
    out = merge_heads(Tensor(np.zeros((2, 3, 5, 4))))
    assert out.shape == (2, 5, 12)


def test_merge_heads_lesson_numbers():
    heads = Tensor(np.array([[HEAD0, HEAD1]], dtype=float))
    assert np.array_equal(merge_heads(heads).data, LESSON)


def test_merge_undoes_split():
    x = np.random.default_rng(1).normal(size=(3, 7, 12))
    back = merge_heads(split_heads(Tensor(x), 4))
    assert np.array_equal(back.data, x)


def test_split_heads_blame_matches_measured_slopes():
    rng = np.random.default_rng(2)
    x = Tensor(rng.normal(size=(2, 3, 4)))
    mix = rng.normal(size=(2, 2, 3, 2))
    assert gradcheck(lambda x: (split_heads(x, 2) * mix).sum(), [x]) < 1e-5


def test_merge_heads_blame_matches_measured_slopes():
    rng = np.random.default_rng(3)
    x = Tensor(rng.normal(size=(2, 2, 3, 2)))
    mix = rng.normal(size=(2, 3, 4))
    assert gradcheck(lambda x: (merge_heads(x) * mix).sum(), [x]) < 1e-5
