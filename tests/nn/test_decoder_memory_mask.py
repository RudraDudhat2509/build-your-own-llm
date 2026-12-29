import numpy as np
import pytest

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.decoder import Decoder
from tinyllm.nn.mask import key_mask


def make(n_layers=3, rope=False, seed=0):
    return Decoder(20, 8, 2, n_layers, rng=np.random.default_rng(seed), rope=rope)


def data(batch=2, words=4, mem_words=5, seed=1):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 20, size=(batch, words))
    memory = Tensor(rng.normal(size=(batch, mem_words, 8)))
    return ids, memory


def test_memory_mask_keeps_the_shape():
    d = make()
    ids, memory = data()
    keep = np.array([[True] * 5, [True, True, True, False, False]])
    assert d(ids, memory, key_mask(keep)).shape == (2, 4, 8)


def test_no_mask_is_the_same_as_before():
    d = make()
    ids, memory = data()
    np.testing.assert_allclose(d(ids, memory).data, d(ids, memory, None).data, atol=1e-12)


def test_all_true_mask_is_the_same_as_no_mask():
    d = make()
    ids, memory = data()
    m = key_mask(np.ones((2, 5), dtype=bool))
    np.testing.assert_allclose(d(ids, memory, m).data, d(ids, memory).data, atol=1e-9)


def test_masked_padding_gives_the_same_answer_as_the_short_sentence():
    d = make()
    ids, memory = data(batch=1)
    keep = np.array([[True, True, True, False, False]])
    padded = d(ids, memory, key_mask(keep)).data
    short = d(ids, Tensor(memory.data[:, :3, :])).data
    np.testing.assert_allclose(padded, short, atol=1e-9)


def test_without_the_mask_padding_changes_the_answer():
    d = make()
    ids, memory = data(batch=1)
    short = d(ids, Tensor(memory.data[:, :3, :])).data
    assert np.abs(d(ids, memory).data - short).max() > 1e-3


def test_what_sits_in_the_padding_cells_does_not_matter():
    d = make()
    ids, memory = data(batch=1)
    m = key_mask(np.array([[True, True, True, False, False]]))
    first = d(ids, memory, m).data
    changed = memory.data.copy()
    changed[:, 3:, :] = 1000.0
    second = d(ids, Tensor(changed), m).data
    np.testing.assert_allclose(first, second, atol=1e-9)


def test_every_block_gets_the_mask_not_just_the_first():
    # with one layer the mask is enough; with 3 layers a block that missed it
    # would let the padding values leak in
    d = make(n_layers=3)
    ids, memory = data(batch=1)
    m = key_mask(np.array([[True, True, False, False, False]]))
    base = d(ids, memory, m).data
    changed = memory.data.copy()
    changed[:, 2:, :] = np.random.default_rng(7).normal(size=(1, 3, 8)) * 5
    np.testing.assert_allclose(base, d(ids, Tensor(changed), m).data, atol=1e-9)


def test_each_row_uses_its_own_mask():
    d = make()
    ids, memory = data(batch=2)
    keep = np.array([[True] * 5, [True, True, False, False, False]])
    both = d(ids, memory, key_mask(keep)).data
    row0 = d(ids[:1], Tensor(memory.data[:1])).data
    row1 = d(ids[1:], Tensor(memory.data[1:, :2, :])).data
    np.testing.assert_allclose(both[0], row0[0], atol=1e-9)
    np.testing.assert_allclose(both[1], row1[0], atol=1e-9)


def test_memory_mask_works_with_rope_on():
    d = make(rope=True)
    ids, memory = data(batch=1)
    keep = np.array([[True, True, True, False, False]])
    padded = d(ids, memory, key_mask(keep)).data
    short = d(ids, Tensor(memory.data[:, :3, :])).data
    np.testing.assert_allclose(padded, short, atol=1e-9)


def test_padding_memory_words_get_no_blame():
    d = make()
    ids, memory = data(batch=1)
    keep = np.array([[True, True, True, False, False]])
    mix = Tensor(np.random.default_rng(5).normal(size=(1, 4, 8)))
    (d(ids, memory, key_mask(keep)) * mix).sum().backward()
    assert np.abs(memory.grad[:, 3:, :]).max() < 1e-9
    assert np.abs(memory.grad[:, :3, :]).max() > 1e-6


def test_memory_mask_is_not_changed_by_the_call():
    d = make()
    ids, memory = data()
    m = key_mask(np.array([[True] * 5, [True, True, True, False, False]]))
    d(ids, memory, m)
    assert m[0, 0, 0].tolist() == [True] * 5
    assert m[1, 0, 0].tolist() == [True, True, True, False, False]


def test_a_row_that_can_see_nothing_raises():
    d = make()
    ids, memory = data()
    with pytest.raises(ValueError):
        d(ids, memory, np.zeros((2, 1, 1, 5), dtype=bool))


def test_memory_mask_can_be_given_by_name():
    d = make()
    ids, memory = data(batch=1)
    m = key_mask(np.array([[True, True, True, False, False]]))
    np.testing.assert_allclose(
        d(ids, memory, memory_mask=m).data, d(ids, memory, m).data, atol=1e-12
    )
