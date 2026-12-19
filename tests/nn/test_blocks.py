import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.blocks import EncoderBlock
from tinyllm.nn.feedforward import FeedForward
from tinyllm.nn.layernorm import LayerNorm
from tinyllm.nn.mask import causal_mask
from tinyllm.nn.multihead import MultiHeadAttention


def small_block(seed=0, dim=8, heads=2):
    return EncoderBlock(dim, heads, rng=np.random.default_rng(seed))


def zero_the_exits(block):
    """Make attention and feed-forward add nothing, so only the shortcut is left."""
    for lin in (block.attn.wo, block.ffn.w2):
        lin.weight.data[:] = 0.0
        lin.bias.data[:] = 0.0


def test_encoder_block_make_parts():
    b = small_block()
    assert isinstance(b.ln1, LayerNorm) and isinstance(b.ln2, LayerNorm)
    assert isinstance(b.attn, MultiHeadAttention) and isinstance(b.ffn, FeedForward)
    assert b.ln1 is not b.ln2


def test_encoder_block_make_hidden_is_passed_on():
    b = EncoderBlock(8, 2, hidden=20, rng=np.random.default_rng(0))
    assert b.ffn.w1.weight.shape == (8, 20)


def test_encoder_block_make_dim_not_a_multiple_raises():
    with pytest.raises(ValueError):
        EncoderBlock(10, 4)


def test_encoder_block_make_same_seed_same_block():
    a, b = small_block(3), small_block(3)
    assert np.array_equal(a.attn.wq.weight.data, b.attn.wq.weight.data)
    assert np.array_equal(a.ffn.w1.weight.data, b.ffn.w1.weight.data)


def test_encoder_block_make_attention_and_ffn_start_different():
    b = small_block()
    assert not np.array_equal(b.attn.wq.weight.data, b.attn.wk.weight.data)
    assert not np.array_equal(b.attn.wo.weight.data, b.ffn.w2.weight.data[:8, :8])


def test_encoder_block_keeps_the_shape():
    x = Tensor(np.random.default_rng(1).normal(size=(3, 5, 8)))
    assert small_block()(x).shape == (3, 5, 8)


def test_encoder_block_with_nothing_added_gives_back_the_input():
    b = small_block()
    zero_the_exits(b)
    x = np.random.default_rng(1).normal(size=(2, 4, 8))
    np.testing.assert_allclose(b(Tensor(x)).data, x, atol=1e-12)


def test_encoder_block_is_input_plus_attention_then_plus_feed_forward():
    b = small_block()
    x = Tensor(np.random.default_rng(1).normal(size=(2, 4, 8)))
    mid = x + b.attn(b.ln1(x))
    want = mid + b.ffn(b.ln2(mid))
    np.testing.assert_allclose(b(x).data, want.data, atol=1e-12)


def test_encoder_block_mask_reaches_attention():
    b = small_block()
    x = Tensor(np.random.default_rng(1).normal(size=(2, 4, 8)))
    mid = x + b.attn(b.ln1(x), mask=causal_mask(4))
    want = mid + b.ffn(b.ln2(mid))
    np.testing.assert_allclose(b(x, mask=causal_mask(4)).data, want.data, atol=1e-12)
    assert not np.allclose(b(x, mask=causal_mask(4)).data, b(x).data)


def test_encoder_block_with_causal_mask_future_words_do_not_change_the_past():
    b = small_block()
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1, 5, 8))
    x2 = x.copy()
    x2[:, 3:] = rng.normal(size=(1, 2, 8))
    a = b(Tensor(x), mask=causal_mask(5)).data
    c = b(Tensor(x2), mask=causal_mask(5)).data
    np.testing.assert_allclose(a[:, :3], c[:, :3], atol=1e-9)


def test_encoder_block_parameters_in_order_and_count():
    b = small_block()
    params = b.parameters()
    assert isinstance(params, list) and len(params) == 2 + 8 + 2 + 4
    want = b.ln1.parameters() + b.attn.parameters() + b.ln2.parameters() + b.ffn.parameters()
    assert all(p is w for p, w in zip(params, want))


def test_encoder_block_blame_reaches_every_parameter():
    b = small_block(dim=4)
    x = Tensor(np.random.default_rng(1).normal(size=(2, 3, 4)))
    mix = np.random.default_rng(2).normal(size=(2, 3, 4))
    (b(x) * mix).sum().backward()
    for p in b.parameters():
        assert p.grad is not None and p.grad.any()


def test_encoder_block_blame_matches_measured_slopes():
    b = EncoderBlock(4, 2, hidden=6, rng=np.random.default_rng(0))
    x = Tensor(np.random.default_rng(1).normal(size=(2, 3, 4)))
    mix = np.random.default_rng(2).normal(size=(2, 3, 4))
    err = gradcheck(lambda x, *_: (b(x) * mix).sum(), [x] + b.parameters())
    assert err < 1e-5
