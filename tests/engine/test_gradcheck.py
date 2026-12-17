import sys
from pathlib import Path

import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck, numerical_grad
from tinyllm.engine.loss import cross_entropy
from tinyllm.engine.tensor import Tensor, concat

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "autograd-engine"))
from value import Value  # noqa: E402


def test_numerical_squares():
    a = Tensor([3.0, 5.0])
    got = numerical_grad(lambda a: (a * a).sum(), [a], a)
    np.testing.assert_allclose(got, [6.0, 10.0], rtol=1e-5)


def test_numerical_works_on_a_table():
    a = Tensor(np.ones((2, 3)))
    got = numerical_grad(lambda a: (a * 3).sum(), [a], a)
    np.testing.assert_allclose(got, np.full((2, 3), 3.0), rtol=1e-5)


def test_numerical_picks_the_right_input():
    a, b = Tensor([2.0, 7.0]), Tensor([10.0, 20.0])
    got = numerical_grad(lambda a, b: (a * b).sum(), [a, b], b)
    np.testing.assert_allclose(got, [2.0, 7.0], rtol=1e-5)


def test_numerical_puts_every_number_back():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    before = a.data.copy()
    numerical_grad(lambda a: (a * a).sum(), [a], a)
    np.testing.assert_array_equal(a.data, before)


# Each case is (function returning one number, shapes of its inputs). Outputs are
# multiplied by uneven weights where a plain sum would hide a wrong gradient.
W23 = np.array([[0.3, -1.2, 0.7], [1.5, 0.4, -0.6]])
OPS = {
    "add_broadcast": (lambda a, b: ((a + b) * W23).sum(), [(2, 3), (3,)]),
    "sub": (lambda a, b: ((a - b) * W23).sum(), [(2, 3), (2, 3)]),
    "rsub": (lambda a: ((2 - a) * W23).sum(), [(2, 3)]),
    "mul_broadcast": (lambda a, b: ((a * b) * W23).sum(), [(2, 3), (2, 1)]),
    "div": (lambda a, b: ((a / b) * W23).sum(), [(2, 3), (2, 3)]),
    "rdiv": (lambda a: ((2 / a) * W23).sum(), [(2, 3)]),
    "pow": (lambda a: ((a**2.5) * W23).sum(), [(2, 3)]),
    "matmul": (lambda a, b: ((a @ b) * W23).sum(), [(2, 4), (4, 3)]),
    "matmul_batched": (lambda a, b: ((a @ b) ** 2).sum(), [(2, 2, 3), (3, 2)]),
    "sum_axis": (lambda a: (a.sum(axis=1) ** 2).sum(), [(2, 3)]),
    "sum_keepdims": (lambda a: (a.sum(axis=0, keepdims=True) ** 2).sum(), [(2, 3)]),
    "mean": (lambda a: (a.mean(axis=0) ** 2).sum(), [(2, 3)]),
    "reshape": (lambda a: (a.reshape(2, 3) * W23).sum(), [(6,)]),
    "transpose": (lambda a: (a.transpose() * W23).sum(), [(3, 2)]),
    "transpose_axes": (lambda a: (a.transpose(2, 0, 1).reshape(2, 3) * W23).sum(), [(1, 3, 2)]),
    "exp": (lambda a: (a.exp() * W23).sum(), [(2, 3)]),
    "log": (lambda a: (a.log() * W23).sum(), [(2, 3)]),
    "tanh": (lambda a: (a.tanh() * W23).sum(), [(2, 3)]),
    "softmax": (lambda a: (a.softmax() * W23).sum(), [(2, 3)]),
    "softmax_axis_0": (lambda a: (a.softmax(axis=0) * W23).sum(), [(2, 3)]),
    "getitem_repeated": (lambda a: (a[[1, 0, 1]] ** 2).sum(), [(3, 2)]),
    "concat": (lambda a, b: (concat([a, b], axis=1) * W23).sum(), [(2, 1), (2, 2)]),
    "cross_entropy": (lambda a: cross_entropy(a, np.array([2, 0])), [(2, 3)]),
}


@pytest.mark.parametrize("name", OPS)
def test_every_op_matches_measured_slopes(name):
    fn, shapes = OPS[name]
    rng = np.random.default_rng(0)
    inputs = [Tensor(rng.uniform(0.5, 1.5, size=shape)) for shape in shapes]
    assert gradcheck(fn, inputs) < 1e-5


def test_gradcheck_catches_a_wrong_backward():
    def broken_square(a):
        out = Tensor(a.data**2, parents=(a,))

        def backward():
            a.grad += out.grad  # should be out.grad * 2 * a.data

        out._backward = backward
        return out.sum()

    assert gradcheck(broken_square, [Tensor([3.0, 4.0])]) > 0.1


def _random_expression(rng, leaves):
    """Build one random calculation out of ops that Tensor and Value share."""
    pool = list(leaves)
    for _ in range(10):
        x = pool[rng.integers(len(pool))]
        y = pool[rng.integers(len(pool))]
        op = rng.integers(6)
        if op == 0:
            new = (x + y).tanh()
        elif op == 1:
            new = (x * y).tanh()
        elif op == 2:
            new = x.tanh()
        elif op == 3:
            new = x.tanh().exp()
        elif op == 4:
            new = (x * x + 1).log()
        else:
            new = (x * x + 1) ** 0.5
        pool.append(new)
    return pool[-1] + pool[-2] + pool[-3]


def test_matches_the_scalar_engine_on_200_random_expressions():
    for seed in range(200):
        start = np.random.default_rng(seed).uniform(0.3, 2.0, size=3)
        tensors = [Tensor(v) for v in start]
        values = [Value(float(v)) for v in start]

        t_out = _random_expression(np.random.default_rng(seed + 1000), tensors)
        v_out = _random_expression(np.random.default_rng(seed + 1000), values)
        t_out.backward()
        v_out.backward()

        np.testing.assert_allclose(t_out.data, v_out.data, rtol=1e-12)
        np.testing.assert_allclose(
            [t.grad for t in tensors], [v.grad for v in values], rtol=1e-9, atol=1e-12
        )


def test_a_small_network_learns_xor():
    rng = np.random.default_rng(0)
    x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = np.array([0, 1, 1, 0])
    w1, b1 = Tensor(rng.normal(size=(2, 8))), Tensor(np.zeros(8))
    w2, b2 = Tensor(rng.normal(size=(8, 2))), Tensor(np.zeros(2))
    params = [w1, b1, w2, b2]

    losses = []
    for _ in range(300):
        for p in params:
            p.zero_grad()
        loss = cross_entropy((x @ w1 + b1).tanh() @ w2 + b2, targets)
        loss.backward()
        for p in params:
            p.data -= 0.5 * p.grad
        losses.append(float(loss.data))

    assert losses[-1] < 0.1 * losses[0]
