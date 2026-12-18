import numpy as np

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.feedforward import FeedForward

# the worked example from the lesson: the, cat, sat, going 2 -> 3 -> 2
SENTENCE = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
W1 = [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]]
B1 = [0.0, 1.0, 0.5]
W2 = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
WANT = [[3.326, 3.326], [-0.154, 1.8], [2.241, 3.354]]


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def lesson_layer():
    layer = FeedForward(2, hidden=3, rng=np.random.default_rng(0))
    layer.w1.weight.data[:] = W1
    layer.w1.bias.data[:] = B1
    layer.w2.weight.data[:] = W2
    layer.w2.bias.data[:] = 0.0
    return layer


def reference(layer, x):
    h = gelu(x @ layer.w1.weight.data + layer.w1.bias.data)
    return h @ layer.w2.weight.data + layer.w2.bias.data


def test_feedforward_make_shapes():
    layer = FeedForward(8, hidden=20)
    assert layer.w1.weight.shape == (8, 20) and layer.w1.bias.shape == (20,)
    assert layer.w2.weight.shape == (20, 8) and layer.w2.bias.shape == (8,)


def test_feedforward_make_hidden_defaults_to_four_times_dim():
    layer = FeedForward(8)
    assert layer.w1.weight.shape == (8, 32) and layer.w2.weight.shape == (32, 8)


def test_feedforward_make_same_seed_same_layer():
    a = FeedForward(4, rng=np.random.default_rng(3))
    b = FeedForward(4, rng=np.random.default_rng(3))
    c = FeedForward(4, rng=np.random.default_rng(4))
    assert np.array_equal(a.w1.weight.data, b.w1.weight.data)
    assert not np.array_equal(a.w1.weight.data, c.w1.weight.data)


def test_feedforward_make_the_two_layers_start_different():
    layer = FeedForward(4, hidden=4, rng=np.random.default_rng(0))
    assert not np.array_equal(layer.w1.weight.data, layer.w2.weight.data)


def test_feedforward_lesson_numbers():
    out = lesson_layer()(Tensor(SENTENCE))
    np.testing.assert_allclose(out.data, WANT, atol=1e-3)


def test_feedforward_keeps_the_shape():
    layer = FeedForward(8, rng=np.random.default_rng(0))
    assert layer(Tensor(np.ones((2, 5, 8)))).shape == (2, 5, 8)


def test_feedforward_matches_plain_numpy():
    layer = FeedForward(6, hidden=10, rng=np.random.default_rng(0))
    layer.w1.bias.data[:] = 0.3
    layer.w2.bias.data[:] = -0.2
    x = np.random.default_rng(1).normal(size=(2, 4, 6))
    np.testing.assert_allclose(layer(Tensor(x)).data, reference(layer, x), atol=1e-9)


def test_feedforward_each_word_on_its_own():
    layer = FeedForward(4, rng=np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1, 3, 4))
    x2 = x.copy()
    x2[:, 2] = rng.normal(size=(1, 4))  # change only the last word
    a = layer(Tensor(x)).data
    b = layer(Tensor(x2)).data
    np.testing.assert_allclose(a[:, :2], b[:, :2], atol=1e-12)
    assert not np.allclose(a[:, 2], b[:, 2])


def test_feedforward_parameters_are_w1_then_w2_weight_then_bias():
    layer = FeedForward(4)
    params = layer.parameters()
    assert isinstance(params, list) and len(params) == 4
    want = [layer.w1.weight, layer.w1.bias, layer.w2.weight, layer.w2.bias]
    assert all(p is w for p, w in zip(params, want))


def test_feedforward_blame_reaches_every_parameter():
    layer = FeedForward(4, rng=np.random.default_rng(0))
    x = Tensor(np.random.default_rng(1).normal(size=(2, 3, 4)))
    mix = np.random.default_rng(2).normal(size=(2, 3, 4))
    (layer(x) * mix).sum().backward()
    for p in layer.parameters():
        assert p.grad is not None and p.grad.any()


def test_feedforward_blame_matches_measured_slopes():
    layer = FeedForward(3, hidden=5, rng=np.random.default_rng(0))
    x = Tensor(np.random.default_rng(1).normal(size=(2, 3, 3)))
    mix = np.random.default_rng(2).normal(size=(2, 3, 3))
    err = gradcheck(lambda x, *_: (layer(x) * mix).sum(), [x] + layer.parameters())
    assert err < 1e-5
