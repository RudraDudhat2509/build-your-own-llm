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


def test_matmul_forward_values_and_parents():
    qty = Tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    price = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    out = qty @ price
    np.testing.assert_allclose(out.data, [[5.0, 8.0], [14.0, 18.0]])
    assert out.parents == (qty, price)


def test_matmul_forward_stack_of_matrices():
    out = Tensor(np.ones((4, 2, 3))) @ Tensor(np.ones((3, 5)))
    assert out.shape == (4, 2, 5)


@pytest.mark.parametrize("left, right", [((3,), (3, 2)), ((2, 3), (3,))])
def test_matmul_forward_rejects_flat_lists(left, right):
    with pytest.raises(ValueError):
        Tensor(np.ones(left)) @ Tensor(np.ones(right))


def test_matmul_forward_wraps_a_plain_array():
    out = Tensor(np.ones((2, 3))) @ np.ones((3, 2))
    assert isinstance(out, Tensor) and all(isinstance(p, Tensor) for p in out.parents)


def test_matmul_forward_wraps_a_plain_list():
    out = Tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]]) @ [[1, 2], [3, 4], [5, 6]]
    np.testing.assert_allclose(out.data, [[5.0, 8.0], [14.0, 18.0]])


def test_matmul_backward_shopping_bill():
    qty = Tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    price = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    (qty @ price).backward(np.ones((2, 2)))
    np.testing.assert_allclose(qty.grad, [[3.0, 7.0, 11.0], [3.0, 7.0, 11.0]])
    np.testing.assert_allclose(price.grad, [[2.0, 2.0], [4.0, 4.0], [1.0, 1.0]])


def test_matmul_backward_uses_the_blame_that_arrived():
    qty = Tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    price = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    (qty @ price).backward([[1.0, 0.0], [0.0, 2.0]])
    np.testing.assert_allclose(qty.grad, [[1.0, 3.0, 5.0], [4.0, 8.0, 12.0]])
    np.testing.assert_allclose(price.grad, [[2.0, 0.0], [1.0, 6.0], [0.0, 2.0]])


def test_matmul_backward_adds_to_blame_already_there():
    a, b = Tensor(np.ones((2, 2))), Tensor(np.ones((2, 2)))
    a.grad += 10.0
    b.grad += 10.0
    out = a @ b
    out.grad = np.ones((2, 2))
    out._backward()
    np.testing.assert_allclose(a.grad, np.full((2, 2), 12.0))
    np.testing.assert_allclose(b.grad, np.full((2, 2), 12.0))


def test_matmul_stack_reuses_the_right_parent():
    q = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    qty = Tensor(np.stack([q, 2 * q]))  # two days
    price = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # one price list for both
    (qty @ price).backward(np.ones((2, 2, 2)))
    np.testing.assert_allclose(qty.grad, np.full((2, 2, 3), [3.0, 7.0, 11.0]))
    np.testing.assert_allclose(price.grad, [[6.0, 6.0], [12.0, 12.0], [3.0, 3.0]])


def test_matmul_stack_reuses_the_left_parent():
    p = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    qty = Tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])  # one shopping list for both
    price = Tensor(np.stack([p, 2 * p]))  # two days of prices
    (qty @ price).backward(np.ones((2, 2, 2)))
    np.testing.assert_allclose(qty.grad, [[9.0, 21.0, 33.0], [9.0, 21.0, 33.0]])
    one_day = [[2.0, 2.0], [4.0, 4.0], [1.0, 1.0]]
    np.testing.assert_allclose(price.grad, [one_day, one_day])


def test_sum_all_values():
    out = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).sum()
    assert isinstance(out, Tensor) and out.shape == ()
    np.testing.assert_allclose(out.data, 21.0)


def test_sum_all_every_number_gets_blamed():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    a.sum().backward()
    np.testing.assert_allclose(a.grad, np.ones((2, 3)))


def test_sum_all_uses_the_blame_that_arrived():
    a = Tensor([10.0, 20.0, 30.0])
    a.sum().backward(5.0)
    np.testing.assert_allclose(a.grad, [5.0, 5.0, 5.0])


def test_sum_all_adds_to_blame_already_there():
    a = Tensor([10.0, 20.0, 30.0])
    (a.sum() + a.sum()).backward()
    np.testing.assert_allclose(a.grad, [2.0, 2.0, 2.0])


@pytest.mark.parametrize(
    "axis, keepdims, arrived, expected",
    [
        (0, False, [5.0, 7.0], [[5.0, 7.0], [5.0, 7.0]]),
        (1, False, [5.0, 7.0], [[5.0, 5.0], [7.0, 7.0]]),
        (-1, False, [5.0, 7.0], [[5.0, 5.0], [7.0, 7.0]]),
        (0, True, [[5.0, 7.0]], [[5.0, 7.0], [5.0, 7.0]]),
        (1, True, [[5.0], [7.0]], [[5.0, 5.0], [7.0, 7.0]]),
        (None, False, 5.0, [[5.0, 5.0], [5.0, 5.0]]),
        ((0, 1), False, 5.0, [[5.0, 5.0], [5.0, 5.0]]),
    ],
)
def test_sum_axis(axis, keepdims, arrived, expected):
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    out = a.sum(axis=axis, keepdims=keepdims)
    np.testing.assert_allclose(out.data, np.sum(a.data, axis=axis, keepdims=keepdims))
    out.backward(arrived)
    np.testing.assert_allclose(a.grad, expected)


@pytest.mark.parametrize(
    "axis, keepdims, blame_each",
    [
        (None, False, 1 / 6),
        (0, False, 1 / 2),
        (1, False, 1 / 3),
        (-1, True, 1 / 3),
        ((0, 1), False, 1 / 6),
    ],
)
def test_mean(axis, keepdims, blame_each):
    a = Tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    out = a.mean(axis=axis, keepdims=keepdims)
    expected = np.mean(a.data, axis=axis, keepdims=keepdims)
    assert out.shape == np.shape(expected)
    np.testing.assert_allclose(out.data, expected)
    out.backward(np.ones(out.shape))
    np.testing.assert_allclose(a.grad, np.full((2, 3), blame_each))


def test_reshape_values():
    out = Tensor(np.arange(6)).reshape(2, 3)
    np.testing.assert_allclose(out.data, [[0, 1, 2], [3, 4, 5]])


def test_reshape_blame_goes_back_to_the_same_numbers():
    a = Tensor(np.arange(6))
    a.reshape(2, 3).backward([[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]])
    assert a.grad.shape == (6,)
    np.testing.assert_allclose(a.grad, [10, 11, 12, 13, 14, 15])


def test_reshape_with_minus_one():
    assert Tensor(np.arange(6)).reshape(3, -1).shape == (3, 2)


def test_reshape_adds_to_blame_already_there():
    a = Tensor(np.arange(6))
    (a.reshape(2, 3).sum() + a.reshape(3, 2).sum()).backward()
    np.testing.assert_allclose(a.grad, np.full(6, 2.0))


def test_transpose_no_axes():
    a = Tensor(np.arange(6).reshape(2, 3))
    out = a.transpose()
    np.testing.assert_allclose(out.data, [[0, 3], [1, 4], [2, 5]])
    out.backward([[10.0, 11.0], [12.0, 13.0], [14.0, 15.0]])
    np.testing.assert_allclose(a.grad, [[10, 12, 14], [11, 13, 15]])


def test_transpose_with_axes():
    a = Tensor(np.arange(24).reshape(2, 3, 4))
    out = a.transpose(2, 0, 1)
    assert out.shape == (4, 2, 3)
    assert out.data[3, 1, 2] == a.data[1, 2, 3]


def test_transpose_blame_goes_back_to_the_same_numbers():
    a = Tensor(np.arange(24).reshape(2, 3, 4))
    out = a.transpose(2, 0, 1)
    out.backward(out.data.copy())  # each number's blame is its own value
    assert a.grad.shape == (2, 3, 4)
    np.testing.assert_allclose(a.grad, a.data)


def test_transpose_adds_to_blame_already_there():
    a = Tensor(np.arange(6).reshape(2, 3))
    (a.transpose().sum() + a.sum()).backward()
    np.testing.assert_allclose(a.grad, np.full((2, 3), 2.0))


def test_transpose_in_the_middle_of_a_graph():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    (a * 2).transpose(1, 0).sum().backward()
    np.testing.assert_allclose(a.grad, np.full((2, 3), 2.0))


@pytest.mark.parametrize("name", ["exp", "log", "tanh"])
def test_elementwise_function_matches_a_nudge(name):
    x = np.array([[0.3, 0.7, 1.2], [1.5, 2.0, 2.4]])
    arrived = np.array([[1.0, -2.0, 0.5], [3.0, 1.0, -1.0]])
    a = Tensor(x)
    out = getattr(a, name)()
    fn = getattr(np, name)
    np.testing.assert_allclose(out.data, fn(x))
    out.backward(arrived)
    slope = (fn(x + 1e-6) - fn(x - 1e-6)) / 2e-6
    np.testing.assert_allclose(a.grad, arrived * slope, rtol=1e-6)


@pytest.mark.parametrize("name", ["exp", "log", "tanh"])
def test_elementwise_function_in_the_middle_of_a_graph(name):
    a = Tensor([0.5, 1.5])
    (getattr(a * 2, name)() + a).sum().backward()
    fn = getattr(np, name)
    x = np.array([1.0, 3.0])
    slope = (fn(x + 1e-6) - fn(x - 1e-6)) / 2e-6
    np.testing.assert_allclose(a.grad, 2 * slope + 1, rtol=1e-6)


def _softmax_answer(x, axis):
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def test_softmax_basic_flat():
    out = Tensor([2.0, 1.0, -3.0]).softmax()
    np.testing.assert_allclose(out.data, [0.7275, 0.2676, 0.0049], atol=1e-4)


@pytest.mark.parametrize("axis", [0, 1])
def test_softmax_basic_table(axis):
    x = np.array([[0.0, 0.0], [np.log(3.0), 0.0]])
    out = Tensor(x).softmax(axis=axis)
    np.testing.assert_allclose(out.data, _softmax_answer(x, axis))


@pytest.mark.parametrize("axis", [0, 1])
def test_softmax_basic_blame(axis):
    x = np.array([[1.0, 2.0], [0.5, -1.0]])
    arrived = np.array([[1.0, -2.0], [0.5, 3.0]])
    a = Tensor(x)
    a.softmax(axis=axis).backward(arrived)
    expected = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        nudge = np.zeros_like(x)
        nudge[i] = 1e-6
        change = _softmax_answer(x + nudge, axis) - _softmax_answer(x - nudge, axis)
        expected[i] = (change * arrived).sum() / 2e-6
    np.testing.assert_allclose(a.grad, expected, rtol=1e-5)


def test_softmax_big_scores():
    a = Tensor([1000.0, 0.0])
    out = a.softmax()
    np.testing.assert_allclose(out.data, [1.0, 0.0])
    out.backward([1.0, 2.0])
    assert np.isfinite(a.grad).all()


def test_softmax_big_scores_each_row_on_its_own():
    out = Tensor([[1000.0, 999.0], [1.0, 0.0]]).softmax()
    np.testing.assert_allclose(out.data, [[0.7311, 0.2689], [0.7311, 0.2689]], atol=1e-4)


def test_getitem_basic_values():
    a = Tensor([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    np.testing.assert_allclose(a[2].data, [30.0, 31.0])
    np.testing.assert_allclose(a[0:2].data, [[10.0, 11.0], [20.0, 21.0]])


def test_getitem_basic_only_the_picked_row_is_blamed():
    a = Tensor([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    a[2].backward([5.0, 7.0])
    np.testing.assert_allclose(a.grad, [[0.0, 0.0], [0.0, 0.0], [5.0, 7.0]])


def test_getitem_basic_one_cell():
    a = Tensor([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    a[1, 0].backward()
    np.testing.assert_allclose(a.grad, [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])


def test_getitem_basic_in_the_middle_of_a_graph():
    a = Tensor(np.ones((3, 2)))
    (a * 2)[0].sum().backward()
    np.testing.assert_allclose(a.grad, [[2.0, 2.0], [0.0, 0.0], [0.0, 0.0]])


def test_getitem_basic_adds_to_blame_already_there():
    a = Tensor(np.ones((3, 2)))
    (a[0].sum() + a.sum()).backward()
    np.testing.assert_allclose(a.grad, [[2.0, 2.0], [1.0, 1.0], [1.0, 1.0]])


def test_getitem_twice_same_row_is_blamed_twice():
    a = Tensor([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    a[[2, 0, 2]].sum().backward()
    np.testing.assert_allclose(a.grad, [[1.0, 1.0], [0.0, 0.0], [2.0, 2.0]])


def test_getitem_twice_different_blame_each_time():
    a = Tensor([10.0, 20.0, 30.0])
    a[np.array([1, 1, 1])].backward([1.0, 2.0, 4.0])
    np.testing.assert_allclose(a.grad, [0.0, 7.0, 0.0])


def test_concat_values():
    from tinyllm.engine.tensor import concat

    out = concat([Tensor([1.0, 2.0]), Tensor([3.0, 4.0, 5.0])], axis=0)
    np.testing.assert_allclose(out.data, [1.0, 2.0, 3.0, 4.0, 5.0])


def test_concat_each_parent_gets_its_own_piece():
    from tinyllm.engine.tensor import concat

    a, b, c = Tensor([1.0, 2.0]), Tensor([3.0, 4.0, 5.0]), Tensor([6.0])
    concat([a, b, c], axis=0).backward([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    np.testing.assert_allclose(a.grad, [10.0, 20.0])
    np.testing.assert_allclose(b.grad, [30.0, 40.0, 50.0])
    np.testing.assert_allclose(c.grad, [60.0])


@pytest.mark.parametrize("axis", [1, -1])
def test_concat_side_by_side(axis):
    from tinyllm.engine.tensor import concat

    a, b = Tensor(np.ones((2, 2))), Tensor(np.ones((2, 1)))
    out = concat([a, b], axis=axis)
    assert out.shape == (2, 3)
    out.backward([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_allclose(a.grad, [[1.0, 2.0], [4.0, 5.0]])
    np.testing.assert_allclose(b.grad, [[3.0], [6.0]])


def test_concat_same_tensor_twice():
    from tinyllm.engine.tensor import concat

    a = Tensor([1.0, 2.0])
    concat([a, a], axis=0).backward([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(a.grad, [4.0, 6.0])


def test_concat_in_the_middle_of_a_graph():
    from tinyllm.engine.tensor import concat

    a, b = Tensor([1.0, 2.0]), Tensor([3.0])
    concat([a * 2, b], axis=0).sum().backward()
    np.testing.assert_allclose(a.grad, [2.0, 2.0])


def test_zero_grad():
    a = Tensor([1.0, 2.0])
    (a + 1.0).backward(np.ones(2))
    a.zero_grad()
    np.testing.assert_allclose(a.grad, [0.0, 0.0])
