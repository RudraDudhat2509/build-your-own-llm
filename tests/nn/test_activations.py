import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.activations import gelu

# the worked example from the lesson
X = [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]
WANT = [-0.004, -0.159, -0.154, 0.0, 0.346, 0.841, 2.996]


def reference(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def test_gelu_lesson_numbers():
    np.testing.assert_allclose(gelu(Tensor(X)).data, WANT, atol=1e-3)


def test_gelu_is_a_tensor():
    assert isinstance(gelu(Tensor(X)), Tensor)


def test_gelu_zero_stays_zero():
    assert gelu(Tensor([0.0])).data[0] == 0.0


def test_gelu_big_positive_passes_through_big_negative_goes_to_zero():
    out = gelu(Tensor([10.0, -10.0])).data
    np.testing.assert_allclose(out, [10.0, 0.0], atol=1e-6)


def test_gelu_keeps_the_shape():
    assert gelu(Tensor(np.ones((2, 3, 4)))).shape == (2, 3, 4)


def test_gelu_matches_the_formula_on_random_numbers():
    x = np.random.default_rng(0).normal(scale=2.0, size=(4, 5))
    np.testing.assert_allclose(gelu(Tensor(x)).data, reference(x), atol=1e-12)


def test_gelu_matches_pytorch():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(1).normal(scale=2.0, size=(4, 5))
    want = torch.nn.functional.gelu(torch.tensor(x), approximate="tanh").numpy()
    np.testing.assert_allclose(gelu(Tensor(x)).data, want, atol=1e-9)


def test_gelu_blame_matches_measured_slopes():
    x = Tensor(np.random.default_rng(2).normal(size=(3, 4)))
    mix = np.random.default_rng(3).normal(size=(3, 4))
    assert gradcheck(lambda x: (gelu(x) * mix).sum(), [x]) < 1e-5
