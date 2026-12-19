import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.mask import causal_mask
from tinyllm.nn.multihead import MultiHeadAttention


def layer(rope, seed=0, dim=8, heads=2):
    return MultiHeadAttention(dim, heads, rng=np.random.default_rng(seed), rope=rope)


def data(seed, *shape):
    return np.random.default_rng(seed).normal(size=shape)


def reference(lyr, x, mask=None):
    """Self-attention with RoPE in plain numpy, using the layer's own weights."""
    b, t, d = x.shape
    h = lyr.n_heads
    hd = d // h

    def project(l):
        w, bias = l.weight.data, l.bias.data
        return (x @ w + bias).reshape(b, t, h, hd).transpose(0, 2, 1, 3)

    def turn(a):
        freq = 10000.0 ** (-np.arange(0, hd, 2) / hd)
        ang = np.arange(t)[:, None] * freq[None, :]
        cos, sin = np.cos(ang), np.sin(ang)
        p, q = a[..., : hd // 2], a[..., hd // 2 :]
        return np.concatenate([p * cos - q * sin, p * sin + q * cos], axis=-1)

    q, k, v = turn(project(lyr.wq)), turn(project(lyr.wk)), project(lyr.wv)
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(hd)
    if mask is not None:
        s = s + np.where(mask, 0.0, -1e9)
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    w = e / e.sum(axis=-1, keepdims=True)
    merged = (w @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
    return merged @ lyr.wo.weight.data + lyr.wo.bias.data


def test_rope_attention_make_default_still_works_without_rope():
    out = MultiHeadAttention(8, 2, rng=np.random.default_rng(0))(Tensor(data(1, 2, 5, 8)))
    assert out.shape == (2, 5, 8)


def test_rope_attention_make_odd_head_dim_raises():
    with pytest.raises(ValueError):
        MultiHeadAttention(6, 2, rope=True)  # head_dim 3 cannot be paired


def test_rope_attention_make_odd_head_dim_is_fine_without_rope():
    MultiHeadAttention(6, 2, rope=False)


def test_rope_attention_make_same_weights_with_or_without_rope():
    a, b = layer(False, 3), layer(True, 3)
    assert np.array_equal(a.wq.weight.data, b.wq.weight.data)
    assert len(b.parameters()) == 8


def test_rope_attention_matches_plain_numpy():
    lyr = layer(True)
    lyr.wq.bias.data[:] = 0.3
    x = data(1, 2, 6, 8)
    np.testing.assert_allclose(lyr(Tensor(x)).data, reference(lyr, x), atol=1e-9)


def test_rope_attention_with_causal_mask_matches_plain_numpy():
    lyr = layer(True)
    x = data(1, 2, 6, 8)
    got = lyr(Tensor(x), mask=causal_mask(6)).data
    np.testing.assert_allclose(got, reference(lyr, x, mask=causal_mask(6)), atol=1e-9)


def test_rope_attention_changes_the_answer():
    x = Tensor(data(1, 1, 5, 8))
    assert not np.allclose(layer(True)(x).data, layer(False)(x).data)


def test_rope_attention_knows_word_order_and_plain_attention_does_not():
    x = data(2, 1, 5, 8)
    perm = [3, 0, 4, 1, 2]
    plain, ropey = layer(False), layer(True)
    # without position info, shuffling the words just shuffles the output rows
    np.testing.assert_allclose(
        plain(Tensor(x[:, perm])).data, plain(Tensor(x)).data[:, perm], atol=1e-9
    )
    # with RoPE it does not
    assert not np.allclose(ropey(Tensor(x[:, perm])).data, ropey(Tensor(x)).data[:, perm])


def test_rope_attention_cross_attention_is_not_turned():
    x, ctx = Tensor(data(1, 2, 3, 8)), Tensor(data(2, 2, 6, 8))
    np.testing.assert_allclose(
        layer(True)(x, context=ctx).data, layer(False)(x, context=ctx).data, atol=1e-12
    )


def test_rope_attention_causal_future_words_do_not_change_the_past():
    lyr = layer(True)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1, 5, 8))
    x2 = x.copy()
    x2[:, 3:] = rng.normal(size=(1, 2, 8))
    a = lyr(Tensor(x), mask=causal_mask(5)).data
    b = lyr(Tensor(x2), mask=causal_mask(5)).data
    np.testing.assert_allclose(a[:, :3], b[:, :3], atol=1e-9)


def test_rope_attention_blame_matches_measured_slopes():
    lyr = MultiHeadAttention(4, 2, rng=np.random.default_rng(0), rope=True)
    x = Tensor(data(1, 2, 3, 4))
    mix = data(2, 2, 3, 4)
    err = gradcheck(lambda x, *_: (lyr(x) * mix).sum(), [x] + lyr.parameters())
    assert err < 1e-5
