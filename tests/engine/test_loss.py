import numpy as np

from tinyllm.engine.loss import cross_entropy
from tinyllm.engine.tensor import Tensor


def test_cross_basic_no_idea_is_log_of_classes():
    loss = cross_entropy(Tensor(np.zeros((1, 3))), np.array([1]))
    assert isinstance(loss, Tensor) and loss.shape == ()
    np.testing.assert_allclose(loss.data, np.log(3))


def test_cross_basic_picks_the_right_answer():
    logits = Tensor(np.log([[0.7, 0.2, 0.1]]))
    np.testing.assert_allclose(cross_entropy(logits, np.array([0])).data, -np.log(0.7))
    np.testing.assert_allclose(cross_entropy(logits, np.array([2])).data, -np.log(0.1))


def test_cross_basic_averages_the_rows():
    logits = Tensor(np.log([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]))
    loss = cross_entropy(logits, np.array([0, 2]))
    np.testing.assert_allclose(loss.data, -(np.log(0.7) + np.log(0.6)) / 2)


def test_cross_stable_confidently_wrong():
    logits = Tensor([[1000.0, 0.0]])
    loss = cross_entropy(logits, np.array([1]))
    np.testing.assert_allclose(loss.data, 1000.0)
    loss.backward()
    np.testing.assert_allclose(logits.grad, [[1.0, -1.0]])


def test_cross_stable_each_row_on_its_own():
    logits = Tensor([[1000.0, 0.0], [0.0, 0.0]])
    loss = cross_entropy(logits, np.array([1, 0]))
    np.testing.assert_allclose(loss.data, (1000.0 + np.log(2)) / 2)


def test_cross_basic_blame_is_probs_minus_one_hot():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    logits = Tensor(np.log(probs))
    cross_entropy(logits, np.array([0, 2])).backward()
    one_hot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(logits.grad, (probs - one_hot) / 2)
