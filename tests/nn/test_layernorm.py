import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.layernorm import LayerNorm

# the worked example from the lesson: mean 5, spread squared 5
LESSON = [2.0, 4.0, 6.0, 8.0]
NORMED = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(5.0 + 1e-5)  # about -1.342 ... 1.342


def test_layernorm_make_gamma_ones_beta_zeros():
    layer = LayerNorm(4)
    assert isinstance(layer.gamma, Tensor) and layer.gamma.shape == (4,)
    assert isinstance(layer.beta, Tensor) and layer.beta.shape == (4,)
    assert np.array_equal(layer.gamma.data, np.ones(4))
    assert not layer.beta.data.any()


def test_layernorm_lesson_numbers():
    out = LayerNorm(4)(Tensor([LESSON]))
    np.testing.assert_allclose(out.data, [NORMED], atol=1e-6)


def test_layernorm_big_numbers_give_the_same_answer():
    out = LayerNorm(4)(Tensor([[100.0, 200.0, 300.0, 400.0]]))
    np.testing.assert_allclose(out.data, [NORMED], atol=1e-3)


def test_layernorm_shifted_numbers_give_the_same_answer():
    out = LayerNorm(4)(Tensor([[12.0, 14.0, 16.0, 18.0]]))
    np.testing.assert_allclose(out.data, [NORMED], atol=1e-6)


def test_layernorm_every_vector_ends_with_mean_0_and_spread_1():
    x = np.random.default_rng(0).normal(5.0, 3.0, size=(2, 3, 8))
    out = LayerNorm(8)(Tensor(x)).data
    np.testing.assert_allclose(out.mean(axis=-1), np.zeros((2, 3)), atol=1e-6)
    np.testing.assert_allclose(out.var(axis=-1), np.ones((2, 3)), atol=1e-3)


def test_layernorm_no_spread_gives_zeros_not_nan():
    out = LayerNorm(4)(Tensor([[3.0, 3.0, 3.0, 3.0]]))
    assert np.array_equal(out.data, np.zeros((1, 4)))


def test_layernorm_keeps_the_shape():
    assert LayerNorm(4)(Tensor(np.ones((2, 3, 4)))).shape == (2, 3, 4)


def test_layernorm_each_word_on_its_own():
    layer = LayerNorm(4)
    both = layer(Tensor([LESSON, [1.0, 0.0, 5.0, 2.0]])).data
    second = layer(Tensor([[1.0, 0.0, 5.0, 2.0]])).data
    np.testing.assert_allclose(both[1], second[0], atol=1e-9)


def test_layernorm_gamma_and_beta_are_applied():
    layer = LayerNorm(4)
    layer.gamma.data[:] = 2.0
    layer.beta.data[:] = 1.0
    out = layer(Tensor([LESSON]))
    np.testing.assert_allclose(out.data, [NORMED * 2.0 + 1.0], atol=1e-6)


def test_layernorm_parameters_are_gamma_then_beta_in_a_list():
    layer = LayerNorm(4)
    params = layer.parameters()
    assert isinstance(params, list) and len(params) == 2
    assert params[0] is layer.gamma and params[1] is layer.beta


def test_layernorm_blame_matches_measured_slopes():
    rng = np.random.default_rng(0)
    layer = LayerNorm(4)
    layer.gamma.data[:] = rng.normal(1.0, 0.5, size=4)
    layer.beta.data[:] = rng.normal(size=4)
    x = Tensor(rng.normal(size=(2, 3, 4)))
    mix = rng.normal(size=(2, 3, 4))  # plain sum of a normalised vector is 0, so mix it
    err = gradcheck(lambda x, g, b: (layer(x) * mix).sum(), [x, layer.gamma, layer.beta])
    assert err < 1e-5


def test_layernorm_blame_reaches_gamma_and_beta():
    layer = LayerNorm(4)
    layer(Tensor([LESSON, LESSON])).sum().backward()
    np.testing.assert_allclose(layer.beta.grad, [2.0, 2.0, 2.0, 2.0])
    assert layer.gamma.grad.any()
