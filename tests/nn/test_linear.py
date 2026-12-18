import numpy as np
import pytest

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.linear import Linear

# the worked example from the lesson
W = [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]]
B = [0.0, 1.0, 0.5]
SENTENCE = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]  # the, cat, sat


def lesson_layer():
    layer = Linear(2, 3, rng=np.random.default_rng(0))
    layer.weight.data[:] = W
    layer.bias.data[:] = B
    return layer


def test_linear_make_shapes_and_zero_bias():
    layer = Linear(2, 3)
    assert isinstance(layer.weight, Tensor) and layer.weight.shape == (2, 3)
    assert isinstance(layer.bias, Tensor) and layer.bias.shape == (3,)
    assert not layer.bias.data.any()


def test_linear_make_same_seed_same_weights():
    a = Linear(4, 5, rng=np.random.default_rng(7))
    b = Linear(4, 5, rng=np.random.default_rng(7))
    c = Linear(4, 5, rng=np.random.default_rng(8))
    np.testing.assert_array_equal(a.weight.data, b.weight.data)
    assert not np.array_equal(a.weight.data, c.weight.data)


def test_linear_make_weights_are_scaled_by_the_input_size():
    layer = Linear(400, 400, rng=np.random.default_rng(0))
    assert layer.weight.data.std() == pytest.approx(1 / np.sqrt(400), rel=0.05)


def test_linear_call_one_row():
    out = lesson_layer()(Tensor([[1.0, 2.0]]))
    np.testing.assert_allclose(out.data, [[1.0, 3.0, 0.5]])


def test_linear_call_a_sentence_row_by_row():
    out = lesson_layer()(Tensor(SENTENCE))
    np.testing.assert_allclose(out.data, [[1.0, 1.0, 2.5], [0.0, 2.0, -0.5], [1.0, 2.0, 1.5]])


def test_linear_call_keeps_the_batch_shape():
    out = Linear(2, 3)(Tensor(np.ones((4, 5, 2))))
    assert out.shape == (4, 5, 3)


def test_linear_call_refuses_a_flat_list():
    with pytest.raises(ValueError):
        Linear(2, 3)(Tensor([1.0, 2.0]))


def test_linear_parameters_are_weight_then_bias():
    layer = Linear(2, 3)
    params = layer.parameters()
    assert len(params) == 2 and params[0] is layer.weight and params[1] is layer.bias


def test_linear_blame_reaches_weight_and_bias():
    layer = lesson_layer()
    layer(Tensor(SENTENCE)).sum().backward()
    np.testing.assert_allclose(layer.bias.grad, [3.0, 3.0, 3.0])
    np.testing.assert_allclose(layer.weight.grad, [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])


def test_linear_blame_adds_up_when_the_layer_is_used_twice():
    layer = lesson_layer()
    x = Tensor(SENTENCE)
    (layer(x).sum() + layer(x).sum()).backward()
    np.testing.assert_allclose(layer.bias.grad, [6.0, 6.0, 6.0])
