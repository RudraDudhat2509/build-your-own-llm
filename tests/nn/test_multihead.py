import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.mask import causal_mask
from tinyllm.nn.multihead import MultiHeadAttention

# the worked example from the lesson: the, cat, sat with 4 numbers each, 2 heads
LESSON = [[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0]]
LESSON_OUT = [[0.8, 0.6, 0.75, 0.75], [0.6, 0.8, 0.8, 0.6], [0.75, 0.75, 0.6, 0.8]]


def identity_layer(dim=4, n_heads=2):
    """A layer whose four Linears do nothing, so only the heads act on the numbers."""
    layer = MultiHeadAttention(dim, n_heads, rng=np.random.default_rng(0))
    for lin in (layer.wq, layer.wk, layer.wv, layer.wo):
        lin.weight.data[:] = np.eye(dim)
        lin.bias.data[:] = 0.0
    return layer


def lin(layer):  # (weight, bias) of a Linear as plain arrays
    return layer.weight.data, layer.bias.data


def reference(layer, x, context=None, mask=None):
    """The same layer done in plain numpy, using the layer's own weights."""
    ctx = x if context is None else context
    b, t, d = x.shape
    h = layer.n_heads
    hd = d // h

    def project(l, a):
        w, bias = lin(l)
        return (a @ w + bias).reshape(a.shape[0], a.shape[1], h, hd).transpose(0, 2, 1, 3)

    q, k, v = project(layer.wq, x), project(layer.wk, ctx), project(layer.wv, ctx)
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(hd)
    if mask is not None:
        s = s + np.where(mask, 0.0, -1e9)
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    w = e / e.sum(axis=-1, keepdims=True)
    merged = (w @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
    wo, bo = lin(layer.wo)
    return merged @ wo + bo


def test_multihead_make_four_linears_of_the_right_shape():
    layer = MultiHeadAttention(8, 2)
    for part in (layer.wq, layer.wk, layer.wv, layer.wo):
        assert part.weight.shape == (8, 8) and part.bias.shape == (8,)


def test_multihead_make_not_a_multiple_raises():
    with pytest.raises(ValueError):
        MultiHeadAttention(10, 4)


def test_multihead_make_projections_start_different():
    layer = MultiHeadAttention(8, 2, rng=np.random.default_rng(0))
    ws = [p.weight.data for p in (layer.wq, layer.wk, layer.wv, layer.wo)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(ws[i], ws[j])


def test_multihead_make_same_seed_same_layer():
    a = MultiHeadAttention(8, 2, rng=np.random.default_rng(3))
    b = MultiHeadAttention(8, 2, rng=np.random.default_rng(3))
    assert np.array_equal(a.wq.weight.data, b.wq.weight.data)
    assert np.array_equal(a.wo.weight.data, b.wo.weight.data)


def test_multihead_lesson_numbers():
    out = identity_layer()(Tensor([LESSON]))
    np.testing.assert_allclose(out.data, [LESSON_OUT], atol=1e-2)


def test_multihead_keeps_the_shape():
    layer = MultiHeadAttention(8, 2, rng=np.random.default_rng(0))
    x = Tensor(np.random.default_rng(1).normal(size=(3, 5, 8)))
    assert layer(x).shape == (3, 5, 8)


def test_multihead_matches_plain_numpy():
    layer = MultiHeadAttention(8, 4, rng=np.random.default_rng(0))
    layer.wq.bias.data[:] = 0.3  # make biases matter
    layer.wo.bias.data[:] = -0.2
    x = np.random.default_rng(1).normal(size=(2, 5, 8))
    np.testing.assert_allclose(layer(Tensor(x)).data, reference(layer, x), atol=1e-9)


def test_multihead_one_head_matches_plain_numpy():
    layer = MultiHeadAttention(6, 1, rng=np.random.default_rng(2))
    x = np.random.default_rng(3).normal(size=(2, 4, 6))
    np.testing.assert_allclose(layer(Tensor(x)).data, reference(layer, x), atol=1e-9)


def test_multihead_with_causal_mask_matches_plain_numpy():
    layer = MultiHeadAttention(8, 2, rng=np.random.default_rng(0))
    x = np.random.default_rng(1).normal(size=(2, 5, 8))
    got = layer(Tensor(x), mask=causal_mask(5))
    np.testing.assert_allclose(got.data, reference(layer, x, mask=causal_mask(5)), atol=1e-9)


def test_multihead_causal_future_words_do_not_change_the_past():
    layer = MultiHeadAttention(8, 2, rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1, 5, 8))
    x2 = x.copy()
    x2[:, 3:] = rng.normal(size=(1, 2, 8))
    a = layer(Tensor(x), mask=causal_mask(5)).data
    b = layer(Tensor(x2), mask=causal_mask(5)).data
    np.testing.assert_allclose(a[:, :3], b[:, :3], atol=1e-9)
    assert not np.allclose(a[:, 3:], b[:, 3:])


def test_multihead_cross_attention_uses_context_for_keys_and_values():
    layer = MultiHeadAttention(8, 2, rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 8))  # 3 words asking
    ctx = rng.normal(size=(2, 6, 8))  # 6 words answering
    out = layer(Tensor(x), context=Tensor(ctx))
    assert out.shape == (2, 3, 8)
    np.testing.assert_allclose(out.data, reference(layer, x, context=ctx), atol=1e-9)


def test_multihead_cross_attention_changes_when_context_changes():
    layer = MultiHeadAttention(8, 2, rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = Tensor(rng.normal(size=(1, 3, 8)))
    a = layer(x, context=Tensor(rng.normal(size=(1, 4, 8)))).data
    b = layer(x, context=Tensor(rng.normal(size=(1, 4, 8)))).data
    assert not np.allclose(a, b)


def test_multihead_parameters_are_wq_wk_wv_wo_weight_then_bias():
    layer = MultiHeadAttention(4, 2)
    params = layer.parameters()
    assert isinstance(params, list) and len(params) == 8
    want = []
    for part in (layer.wq, layer.wk, layer.wv, layer.wo):
        want += [part.weight, part.bias]
    assert all(p is w for p, w in zip(params, want))


def test_multihead_blame_reaches_every_parameter():
    layer = MultiHeadAttention(4, 2, rng=np.random.default_rng(0))
    x = Tensor(np.random.default_rng(1).normal(size=(2, 3, 4)))
    mix = np.random.default_rng(2).normal(size=(2, 3, 4))
    (layer(x) * mix).sum().backward()
    for p in layer.parameters():
        assert p.grad is not None and p.grad.any()


def test_multihead_blame_matches_measured_slopes():
    layer = MultiHeadAttention(4, 2, rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = Tensor(rng.normal(size=(2, 3, 4)))
    ctx = Tensor(rng.normal(size=(2, 5, 4)))
    mix = rng.normal(size=(2, 3, 4))
    err = gradcheck(
        lambda x, c, *_: (layer(x, context=c) * mix).sum(), [x, ctx] + layer.parameters()
    )
    assert err < 1e-5
