import numpy as np
import pytest

from tinyllm.engine.tensor import Tensor


@pytest.mark.parametrize("data", [[1, 2], 3, np.arange(4)])
def test_stored_as_float_with_zero_grad(data):
    t = Tensor(data)
    assert np.issubdtype(t.data.dtype, np.floating)
    assert t.grad.shape == t.shape
    assert not t.grad.any()


def test_add_values():
    c = Tensor([1.0, 2.0]) + Tensor([10.0, 20.0])
    np.testing.assert_allclose(c.data, [11.0, 22.0])


def test_broadcast_grads():
    a, b = Tensor(np.ones((2, 3))), Tensor([10.0, 20.0, 30.0])
    (a + b).backward(np.ones((2, 3)))
    np.testing.assert_allclose(a.grad, np.ones((2, 3)))
    np.testing.assert_allclose(b.grad, [2.0, 2.0, 2.0])


def test_broadcast_on_left_side():
    a, b = Tensor(5.0), Tensor(np.zeros((2, 3)))
    (a + b).backward(np.ones((2, 3)))
    assert a.grad.shape == ()
    np.testing.assert_allclose(a.grad, 6.0)


@pytest.mark.parametrize("other", [5, 5.0, np.array([5.0, 5.0])])
@pytest.mark.parametrize("flipped", [False, True])
def test_plain_numbers_and_arrays(other, flipped):
    a = Tensor([1.0, 2.0])
    c = other + a if flipped else a + other
    assert isinstance(c, Tensor)
    np.testing.assert_allclose(c.data, [6.0, 7.0])


def test_numpy_number_becomes_a_tensor():
    c = Tensor([1.0, 2.0]) + np.float32(5)
    assert all(isinstance(p, Tensor) for p in c.parents)


def test_add_passes_blame_when_run_by_hand():
    a, b = Tensor(np.ones((2, 3))), Tensor([10.0, 20.0, 30.0])
    out = a + b
    out.grad = np.ones((2, 3))
    out._backward()
    np.testing.assert_allclose(a.grad, np.ones((2, 3)))
    np.testing.assert_allclose(b.grad, [2.0, 2.0, 2.0])


def test_add_passes_blame_to_the_same_tensor_twice():
    a = Tensor([3.0, 4.0])
    out = a + a
    out.grad = np.ones(2)
    out._backward()
    np.testing.assert_allclose(a.grad, [2.0, 2.0])


def test_add_passes_blame_that_arrived_and_nothing_else():
    a, b = Tensor(1.0), Tensor(2.0)
    a.grad += 5.0  # blame `a` already collected from another route
    out = a + b
    out.grad = np.array(1.0)
    out._backward()
    np.testing.assert_allclose(a.grad, 6.0)
    np.testing.assert_allclose(b.grad, 1.0)


def test_parents_first_lists_each_node_once_after_its_parents():
    a = Tensor(1.0)
    b = a + 2.0
    out = (b + 3.0) + (b + 4.0)  # b is used twice
    order = out._parents_first()
    assert len(order) == len(set(order)) == 8
    assert a in order and order[-1] is out
    for node in order:
        for parent in node.parents:
            assert order.index(parent) < order.index(node)


def test_same_tensor_twice():
    a = Tensor(3.0)
    (a + a).backward()
    np.testing.assert_allclose(a.grad, 2.0)


def test_reused_deeper_in_graph():
    a = Tensor(1.0)
    b = a + a
    c = b + a
    (c + b).backward()
    np.testing.assert_allclose(a.grad, 5.0)


def test_very_deep_graph():
    a = Tensor(1.0)
    out = a
    for _ in range(5000):
        out = out + 1.0
    out.backward()
    np.testing.assert_allclose(a.grad, 1.0)


def test_seed_lands_on_the_last_tensor():
    one = Tensor(1.0) + 2.0
    one.backward()  # a single number needs no seed
    np.testing.assert_allclose(one.grad, 1.0)

    many = Tensor([1.0, 2.0]) + 1.0
    many.backward([5.0, 6.0])
    np.testing.assert_allclose(many.grad, [5.0, 6.0])


def test_backward_needs_seed_for_arrays():
    with pytest.raises(ValueError):
        (Tensor([1.0, 2.0]) + 1.0).backward()


def test_wrong_seed_shape():
    with pytest.raises(ValueError):
        (Tensor([1.0, 2.0]) + 1.0).backward(np.ones(3))


def test_backward_twice_adds_once_per_call():
    a = Tensor(1.0)
    out = (a + 1.0) + 1.0
    out.backward()
    out.backward()
    np.testing.assert_allclose(a.grad, 2.0)


def test_zero_grad_clears_collected_blame():
    a = Tensor([1.0, 2.0])
    a.grad += 3.0
    a.zero_grad()
    np.testing.assert_allclose(a.grad, [0.0, 0.0])
    assert a.grad.shape == a.shape


def test_mul_values():
    c = Tensor([2.0, 3.0]) * Tensor([4.0, 5.0])
    np.testing.assert_allclose(c.data, [8.0, 15.0])


def test_mul_grads_are_the_other_value():
    a, b = Tensor([2.0, 3.0]), Tensor([4.0, 5.0])
    (a * b).backward(np.ones(2))
    np.testing.assert_allclose(a.grad, [4.0, 5.0])
    np.testing.assert_allclose(b.grad, [2.0, 3.0])


def test_mul_uses_the_blame_that_arrived():
    a, b = Tensor(3.0), Tensor(4.0)
    (a * b).backward(2.0)
    np.testing.assert_allclose(a.grad, 8.0)
    np.testing.assert_allclose(b.grad, 6.0)


def test_mul_stretched_parent():
    price, quantity = Tensor(5.0), Tensor([1.0, 2.0, 3.0])
    (price * quantity).backward(np.ones(3))
    assert price.grad.shape == ()
    np.testing.assert_allclose(price.grad, 6.0)
    np.testing.assert_allclose(quantity.grad, [5.0, 5.0, 5.0])


def test_mul_same_tensor_twice():
    a = Tensor(3.0)
    (a * a).backward()
    np.testing.assert_allclose(a.grad, 6.0)


@pytest.mark.parametrize("other", [2, 2.0, np.float32(2), np.array([2.0, 2.0])])
@pytest.mark.parametrize("flipped", [False, True])
def test_mul_plain_numbers_and_arrays(other, flipped):
    a = Tensor([1.0, 3.0])
    c = other * a if flipped else a * other
    assert isinstance(c, Tensor)
    np.testing.assert_allclose(c.data, [2.0, 6.0])


def test_mul_and_add_your_first_assignment():
    a, b, c = Tensor(2.0), Tensor(3.0), Tensor(4.0)
    ((a * b + c) * a).backward()
    np.testing.assert_allclose([a.grad, b.grad, c.grad], [16.0, 4.0, 2.0])


def test_neg_values_and_grad():
    a = Tensor([1.0, -2.0])
    out = -a
    np.testing.assert_allclose(out.data, [-1.0, 2.0])
    out.backward(np.ones(2))
    np.testing.assert_allclose(a.grad, [-1.0, -1.0])


def test_sub_values_and_grads():
    a, b = Tensor([5.0, 7.0]), Tensor([1.0, 2.0])
    out = a - b
    np.testing.assert_allclose(out.data, [4.0, 5.0])
    out.backward(np.ones(2))
    np.testing.assert_allclose(a.grad, [1.0, 1.0])
    np.testing.assert_allclose(b.grad, [-1.0, -1.0])


@pytest.mark.parametrize("other", [1, 1.0, np.array([1.0, 1.0]), [1.0, 1.0]])
def test_sub_plain_things(other):
    out = Tensor([5.0, 7.0]) - other
    np.testing.assert_allclose(out.data, [4.0, 6.0])


@pytest.mark.parametrize("other", [10, 10.0, np.array([10.0, 10.0]), [10.0, 10.0]])
def test_rsub_keeps_the_order(other):
    a = Tensor([1.0, 3.0])
    out = other - a
    np.testing.assert_allclose(out.data, [9.0, 7.0])
    out.backward(np.ones(2))
    np.testing.assert_allclose(a.grad, [-1.0, -1.0])


def test_pow_values_and_grad():
    a = Tensor([2.0, 3.0])
    out = a**3
    np.testing.assert_allclose(out.data, [8.0, 27.0])
    out.backward(np.ones(2))
    np.testing.assert_allclose(a.grad, [12.0, 27.0])


def test_pow_uses_the_blame_that_arrived():
    a = Tensor(3.0)
    (a**2).backward(2.0)
    np.testing.assert_allclose(a.grad, 12.0)


def test_pow_negative_one_is_one_over():
    a = Tensor(2.0)
    out = a**-1
    out.backward()
    np.testing.assert_allclose([out.data, a.grad], [0.5, -0.25])


def test_pow_adds_to_blame_already_there():
    a = Tensor(3.0)
    (a**2 + a).backward()
    np.testing.assert_allclose(a.grad, 7.0)


def test_truediv_values_and_grads():
    a, b = Tensor([6.0, 8.0]), Tensor([2.0, 4.0])
    out = a / b
    np.testing.assert_allclose(out.data, [3.0, 2.0])
    out.backward(np.ones(2))
    np.testing.assert_allclose(a.grad, [0.5, 0.25])
    np.testing.assert_allclose(b.grad, [-1.5, -0.5])


@pytest.mark.parametrize("other", [2, 2.0, np.array([2, 2]), [2.0, 2.0]])
def test_truediv_plain_things(other):
    out = Tensor([6.0, 8.0]) / other
    np.testing.assert_allclose(out.data, [3.0, 4.0])


@pytest.mark.parametrize("other", [12, 12.0, np.array([12, 12]), [12.0, 12.0]])
def test_rtruediv_keeps_the_order(other):
    a = Tensor([2.0, 4.0])
    out = other / a
    np.testing.assert_allclose(out.data, [6.0, 3.0])
    out.backward(np.ones(2))
    np.testing.assert_allclose(a.grad, [-3.0, -0.75])


def test_zero_grad():
    a = Tensor([1.0, 2.0])
    (a + 1.0).backward(np.ones(2))
    a.zero_grad()
    np.testing.assert_allclose(a.grad, [0.0, 0.0])
