import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.blocks import DecoderBlock
from tinyllm.nn.feedforward import FeedForward
from tinyllm.nn.layernorm import LayerNorm
from tinyllm.nn.mask import causal_mask
from tinyllm.nn.multihead import MultiHeadAttention


def small_block(seed=0, dim=8, heads=2):
    return DecoderBlock(dim, heads, rng=np.random.default_rng(seed))


def zero_the_exits(block):
    """Make all three steps add nothing, so only the shortcuts are left."""
    for lin in (block.self_attn.wo, block.cross_attn.wo, block.ffn.w2):
        lin.weight.data[:] = 0.0
        lin.bias.data[:] = 0.0


def data(seed, *shape):
    return np.random.default_rng(seed).normal(size=shape)


def test_decoder_block_make_parts():
    b = small_block()
    assert all(isinstance(p, LayerNorm) for p in (b.ln1, b.ln2, b.ln3))
    assert len({id(b.ln1), id(b.ln2), id(b.ln3)}) == 3
    assert isinstance(b.self_attn, MultiHeadAttention)
    assert isinstance(b.cross_attn, MultiHeadAttention)
    assert b.self_attn is not b.cross_attn
    assert isinstance(b.ffn, FeedForward)


def test_decoder_block_make_two_attentions_start_different():
    b = small_block()
    assert not np.array_equal(b.self_attn.wq.weight.data, b.cross_attn.wq.weight.data)


def test_decoder_block_make_hidden_is_passed_on():
    b = DecoderBlock(8, 2, hidden=20, rng=np.random.default_rng(0))
    assert b.ffn.w1.weight.shape == (8, 20)


def test_decoder_block_make_dim_not_a_multiple_raises():
    with pytest.raises(ValueError):
        DecoderBlock(10, 4)


def test_decoder_block_make_same_seed_same_block():
    a, b = small_block(3), small_block(3)
    assert np.array_equal(a.cross_attn.wk.weight.data, b.cross_attn.wk.weight.data)
    assert np.array_equal(a.ffn.w1.weight.data, b.ffn.w1.weight.data)


def test_decoder_block_keeps_the_shape_of_x_when_memory_is_longer():
    out = small_block()(Tensor(data(1, 3, 4, 8)), Tensor(data(2, 3, 7, 8)))
    assert out.shape == (3, 4, 8)


def test_decoder_block_with_nothing_added_gives_back_the_input():
    b = small_block()
    zero_the_exits(b)
    x = data(1, 2, 4, 8)
    out = b(Tensor(x), Tensor(data(2, 2, 5, 8)))
    np.testing.assert_allclose(out.data, x, atol=1e-12)


def test_decoder_block_is_three_steps_in_order():
    b = small_block()
    x = Tensor(data(1, 2, 4, 8))
    memory = Tensor(data(2, 2, 5, 8))
    a = x + b.self_attn(b.ln1(x), mask=causal_mask(4))
    c = a + b.cross_attn(b.ln2(a), context=memory)
    want = c + b.ffn(b.ln3(c))
    np.testing.assert_allclose(b(x, memory).data, want.data, atol=1e-12)


def test_decoder_block_future_words_do_not_change_the_past():
    b = small_block()
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1, 5, 8))
    x2 = x.copy()
    x2[:, 3:] = rng.normal(size=(1, 2, 8))
    memory = Tensor(data(2, 1, 6, 8))
    first = b(Tensor(x), memory).data
    second = b(Tensor(x2), memory).data
    np.testing.assert_allclose(first[:, :3], second[:, :3], atol=1e-9)
    assert not np.allclose(first[:, 3:], second[:, 3:])


def test_decoder_block_first_word_sees_the_whole_input_sentence():
    b = small_block()
    x = Tensor(data(1, 1, 3, 8))
    m1 = data(2, 1, 6, 8)
    m2 = m1.copy()
    m2[:, 5] = data(3, 1, 8)  # change only the LAST word of memory
    out1 = b(x, Tensor(m1)).data
    out2 = b(x, Tensor(m2)).data
    assert not np.allclose(out1[:, 0], out2[:, 0])


def test_decoder_block_parameters_in_order_and_count():
    b = small_block()
    params = b.parameters()
    assert isinstance(params, list) and len(params) == 2 + 8 + 2 + 8 + 2 + 4
    want = (
        b.ln1.parameters()
        + b.self_attn.parameters()
        + b.ln2.parameters()
        + b.cross_attn.parameters()
        + b.ln3.parameters()
        + b.ffn.parameters()
    )
    assert all(p is w for p, w in zip(params, want))


def test_decoder_block_blame_reaches_every_parameter_and_the_memory():
    b = small_block(dim=4)
    x = Tensor(data(1, 2, 3, 4))
    memory = Tensor(data(2, 2, 5, 4))
    (b(x, memory) * data(3, 2, 3, 4)).sum().backward()
    for p in b.parameters():
        assert p.grad is not None and p.grad.any()
    assert memory.grad.any()


def test_decoder_block_blame_matches_measured_slopes():
    b = DecoderBlock(4, 2, hidden=6, rng=np.random.default_rng(0))
    x = Tensor(data(1, 2, 3, 4))
    memory = Tensor(data(2, 2, 5, 4))
    mix = data(3, 2, 3, 4)
    err = gradcheck(lambda x, m, *_: (b(x, m) * mix).sum(), [x, memory] + b.parameters())
    assert err < 1e-5
