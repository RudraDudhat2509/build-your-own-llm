import numpy as np
import pytest

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.blocks import DecoderBlock
from tinyllm.nn.mask import key_mask


def make(rope=False, seed=0):
    return DecoderBlock(8, 2, rng=np.random.default_rng(seed), rope=rope)


def data(batch=2, words=3, mem_words=5, seed=1):
    rng = np.random.default_rng(seed)
    x = Tensor(rng.normal(size=(batch, words, 8)))
    memory = Tensor(rng.normal(size=(batch, mem_words, 8)))
    return x, memory


def test_memory_mask_keeps_the_shape():
    b = make()
    x, memory = data()
    keep = np.array([[True] * 5, [True, True, True, False, False]])
    assert b(x, memory, key_mask(keep)).shape == (2, 3, 8)


def test_no_mask_is_the_same_as_before():
    b = make()
    x, memory = data()
    np.testing.assert_allclose(b(x, memory).data, b(x, memory, None).data, atol=1e-12)


def test_all_true_mask_is_the_same_as_no_mask():
    b = make()
    x, memory = data()
    m = key_mask(np.ones((2, 5), dtype=bool))
    np.testing.assert_allclose(b(x, memory, m).data, b(x, memory).data, atol=1e-9)


def test_masked_padding_gives_the_same_answer_as_the_short_sentence():
    # row 0 has 3 real memory words, then 2 padding words
    b = make()
    x, memory = data(batch=1, words=3, mem_words=5)
    keep = np.array([[True, True, True, False, False]])
    padded = b(x, memory, key_mask(keep)).data
    short = b(x, Tensor(memory.data[:, :3, :])).data
    np.testing.assert_allclose(padded, short, atol=1e-9)


def test_without_the_mask_padding_changes_the_answer():
    b = make()
    x, memory = data(batch=1, words=3, mem_words=5)
    short = b(x, Tensor(memory.data[:, :3, :])).data
    unmasked = b(x, memory).data
    assert np.abs(unmasked - short).max() > 1e-3


def test_what_sits_in_the_padding_cells_does_not_matter():
    b = make()
    x, memory = data(batch=1, words=3, mem_words=5)
    keep = np.array([[True, True, True, False, False]])
    m = key_mask(keep)
    first = b(x, memory, m).data
    changed = memory.data.copy()
    changed[:, 3:, :] = 1000.0
    second = b(x, Tensor(changed), m).data
    np.testing.assert_allclose(first, second, atol=1e-9)


def test_each_row_uses_its_own_mask():
    b = make()
    x, memory = data(batch=2, words=3, mem_words=5)
    keep = np.array([[True] * 5, [True, True, False, False, False]])
    both = b(x, memory, key_mask(keep)).data
    row0 = b(Tensor(x.data[:1]), Tensor(memory.data[:1])).data
    row1 = b(Tensor(x.data[1:]), Tensor(memory.data[1:, :2, :])).data
    np.testing.assert_allclose(both[0], row0[0], atol=1e-9)
    np.testing.assert_allclose(both[1], row1[0], atol=1e-9)


def test_memory_mask_works_with_rope_on():
    b = make(rope=True)
    x, memory = data(batch=1, words=3, mem_words=5)
    keep = np.array([[True, True, True, False, False]])
    padded = b(x, memory, key_mask(keep)).data
    short = b(x, Tensor(memory.data[:, :3, :])).data
    np.testing.assert_allclose(padded, short, atol=1e-9)


def test_memory_mask_does_not_touch_the_self_attention_part():
    # a causal block: changing a later target word must not change an earlier output,
    # with or without a memory mask
    b = make()
    x, memory = data(batch=1, words=4, mem_words=5)
    m = key_mask(np.array([[True, True, True, False, False]]))
    before = b(x, memory, m).data
    changed = x.data.copy()
    changed[:, 3, :] = np.random.default_rng(9).normal(size=8) * 3
    after = b(Tensor(changed), memory, m).data
    np.testing.assert_allclose(before[:, :3, :], after[:, :3, :], atol=1e-9)


def test_padding_memory_words_get_no_blame():
    b = make()
    x, memory = data(batch=1, words=3, mem_words=5)
    keep = np.array([[True, True, True, False, False]])
    mix = Tensor(np.random.default_rng(5).normal(size=(1, 3, 8)))
    (b(x, memory, key_mask(keep)) * mix).sum().backward()
    assert memory.grad is not None
    assert np.abs(memory.grad[:, 3:, :]).max() < 1e-9
    assert np.abs(memory.grad[:, :3, :]).max() > 1e-6


def test_a_full_mask_has_the_same_blame_reach_as_no_mask():
    b = make()
    x, memory = data()
    mix = Tensor(np.random.default_rng(5).normal(size=(2, 3, 8)))
    (b(x, memory, key_mask(np.ones((2, 5), dtype=bool))) * mix).sum().backward()
    assert np.abs(memory.grad).max() > 1e-6


def test_memory_mask_is_not_changed_by_the_call():
    b = make()
    x, memory = data()
    m = key_mask(np.array([[True] * 5, [True, True, True, False, False]]))
    b(x, memory, m)
    assert m[0, 0, 0].tolist() == [True] * 5
    assert m[1, 0, 0].tolist() == [True, True, True, False, False]


def test_a_row_that_can_see_nothing_raises():
    b = make()
    x, memory = data()
    m = np.zeros((2, 1, 1, 5), dtype=bool)
    with pytest.raises(ValueError):
        b(x, memory, m)


def test_memory_mask_can_be_given_by_name():
    b = make()
    x, memory = data(batch=1)
    m = key_mask(np.array([[True, True, True, False, False]]))
    np.testing.assert_allclose(
        b(x, memory, memory_mask=m).data, b(x, memory, m).data, atol=1e-12
    )
