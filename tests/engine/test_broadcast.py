import numpy as np
import pytest

from tinyllm.engine.broadcast import unbroadcast


@pytest.mark.parametrize(
    "grad_shape, shape, expected",
    [
        ((2, 3), (2, 3), np.ones((2, 3))),
        ((2, 3), (3,), np.full((3,), 2.0)),
        ((2, 3), (2, 1), np.full((2, 1), 3.0)),
        ((2, 3), (1, 3), np.full((1, 3), 2.0)),
        ((2, 3), (), np.array(6.0)),
        ((4, 2, 3), (2, 1), np.full((2, 1), 12.0)),
        ((4, 2, 3), (1, 1, 1), np.full((1, 1, 1), 24.0)),
    ],
)
def test_sums_down_to_shape(grad_shape, shape, expected):
    out = unbroadcast(np.ones(grad_shape), shape)
    assert isinstance(out, np.ndarray)
    assert out.shape == shape
    np.testing.assert_allclose(out, expected)


@pytest.mark.parametrize("shape", [(2, 3), (3,)])
def test_returns_new_array_and_keeps_input(shape):
    grad = np.arange(6.0).reshape(2, 3)
    before = grad.copy()
    out = unbroadcast(grad, shape)
    out += 100
    np.testing.assert_array_equal(grad, before)


@pytest.mark.parametrize(
    "grad_shape, shape",
    [((2, 3), (2,)), ((3,), (2, 3)), ((2, 3), (1, 2, 3)), ((2, 3), (4, 1))],
)
def test_impossible_shapes_raise(grad_shape, shape):
    with pytest.raises(ValueError):
        unbroadcast(np.ones(grad_shape), shape)


def test_random_shapes():
    """For any x: sum(stretched x * grad) equals sum(x * unbroadcast(grad))."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        full = tuple(int(n) for n in rng.integers(1, 4, size=rng.integers(0, 5)))
        kept = full[rng.integers(0, len(full) + 1):]
        shape = tuple(1 if rng.random() < 0.4 else n for n in kept)
        x, grad = rng.normal(size=shape), rng.normal(size=full)
        np.testing.assert_allclose(
            np.sum(np.broadcast_to(x, full) * grad),
            np.sum(x * unbroadcast(grad, shape)),
            atol=1e-9,
        )
