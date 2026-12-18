import numpy as np
import pytest

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.embedding import Embedding
from tinyllm.nn.linear import Linear

# the worked example from the lesson: word 0 = the, 1 = cat, 2 = sat
TABLE = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]


def lesson_table():
    emb = Embedding(3, 2, rng=np.random.default_rng(0))
    emb.weight.data[:] = TABLE
    return emb


def test_embedding_make_shape():
    emb = Embedding(10, 4)
    assert isinstance(emb.weight, Tensor) and emb.weight.shape == (10, 4)


def test_embedding_make_same_seed_same_weights():
    a = Embedding(5, 3, rng=np.random.default_rng(7))
    b = Embedding(5, 3, rng=np.random.default_rng(7))
    c = Embedding(5, 3, rng=np.random.default_rng(8))
    assert np.array_equal(a.weight.data, b.weight.data)
    assert not np.array_equal(a.weight.data, c.weight.data)


def test_embedding_make_no_rng_gives_fresh_weights():
    a = Embedding(5, 3)
    b = Embedding(5, 3)
    assert not np.array_equal(a.weight.data, b.weight.data)


def test_embedding_make_weights_are_small():
    emb = Embedding(500, 40, rng=np.random.default_rng(0))
    assert emb.weight.data.std() == pytest.approx(0.02, rel=0.1)


def test_embedding_lookup_gives_the_rows():
    out = lesson_table()(np.array([2, 1, 1, 0]))
    assert np.array_equal(out.data, [[1, 1], [0, 1], [0, 1], [1, 0]])


def test_embedding_lookup_is_a_tensor():
    assert isinstance(lesson_table()(np.array([0, 1])), Tensor)


def test_embedding_lookup_batch_shape():
    out = Embedding(10, 4)(np.array([[0, 1, 2], [3, 4, 5]]))
    assert out.shape == (2, 3, 4)


def test_embedding_lookup_same_word_same_row():
    out = lesson_table()(np.array([1, 1]))
    assert np.array_equal(out.data[0], out.data[1])


def test_embedding_lookup_id_too_big_raises():
    with pytest.raises(ValueError):
        lesson_table()(np.array([0, 3]))


def test_embedding_lookup_negative_id_raises():
    with pytest.raises(ValueError):
        lesson_table()(np.array([0, -1]))


def test_embedding_blame_goes_to_used_rows_and_adds_up():
    emb = lesson_table()
    emb(np.array([2, 1, 1, 0])).sum().backward()
    assert np.array_equal(emb.weight.grad, [[1, 1], [2, 2], [1, 1]])


def test_embedding_blame_unused_rows_stay_zero():
    emb = lesson_table()
    emb(np.array([0, 0])).sum().backward()
    assert np.array_equal(emb.weight.grad, [[2, 2], [0, 0], [0, 0]])


def test_embedding_then_linear_blame_reaches_the_table():
    emb = lesson_table()
    layer = Linear(2, 3, rng=np.random.default_rng(0))
    layer(emb(np.array([0, 1, 2]))).sum().backward()
    assert emb.weight.grad.any()
    assert layer.weight.grad.any()


def test_embedding_parameters_is_a_list_with_weight():
    emb = Embedding(3, 2)
    params = emb.parameters()
    assert isinstance(params, list) and len(params) == 1
    assert params[0] is emb.weight
