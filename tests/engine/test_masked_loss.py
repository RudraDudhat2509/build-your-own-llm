import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.loss import cross_entropy, masked_cross_entropy
from tinyllm.engine.tensor import Tensor


def logits_of(seed, batch=2, words=3, vocab=5):
    return Tensor(np.random.default_rng(seed).normal(size=(batch, words, vocab)))


def by_hand(logits, targets, keep):
    """Average of -log softmax at the right word, over kept cells only."""
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    total, count = 0.0, 0
    for b in range(logits.shape[0]):
        for w in range(logits.shape[1]):
            if keep[b, w]:
                total += -logp[b, w, targets[b, w]]
                count += 1
    return total / count


TARGETS = np.array([[1, 4, 0], [2, 3, 3]])
KEEP = np.array([[True, True, True], [True, True, False]])


def test_loss_is_one_number():
    out = masked_cross_entropy(logits_of(1), TARGETS, KEEP)
    assert isinstance(out, Tensor)
    assert out.data.shape == ()


def test_loss_matches_the_by_hand_average():
    lg = logits_of(1)
    out = masked_cross_entropy(lg, TARGETS, KEEP)
    np.testing.assert_allclose(out.data, by_hand(lg.data, TARGETS, KEEP), atol=1e-9)


def test_all_real_equals_plain_cross_entropy_on_flattened_cells():
    lg = logits_of(2)
    keep = np.ones((2, 3), dtype=bool)
    flat = Tensor(lg.data.reshape(6, 5))
    expected = cross_entropy(flat, TARGETS.reshape(6)).data
    np.testing.assert_allclose(masked_cross_entropy(lg, TARGETS, keep).data, expected, atol=1e-9)


def test_logits_in_padding_cells_do_not_matter():
    lg = logits_of(3)
    first = masked_cross_entropy(lg, TARGETS, KEEP).data
    changed = lg.data.copy()
    changed[1, 2, :] = 500.0
    second = masked_cross_entropy(Tensor(changed), TARGETS, KEEP).data
    np.testing.assert_allclose(first, second, atol=1e-12)


def test_targets_in_padding_cells_do_not_matter():
    lg = logits_of(3)
    first = masked_cross_entropy(lg, TARGETS, KEEP).data
    other = TARGETS.copy()
    other[1, 2] = 0
    second = masked_cross_entropy(lg, other, KEEP).data
    np.testing.assert_allclose(first, second, atol=1e-12)


def test_average_is_over_real_cells_not_all_cells():
    # 5 real cells out of 6: dividing by 6 would give a smaller number
    lg = logits_of(4)
    out = masked_cross_entropy(lg, TARGETS, KEEP).data
    summed = by_hand(lg.data, TARGETS, KEEP) * 5
    np.testing.assert_allclose(out, summed / 5, atol=1e-9)
    assert abs(out - summed / 6) > 1e-3


def test_average_is_over_cells_not_an_average_of_row_averages():
    lg = logits_of(5)
    keep = np.array([[True, False, False], [True, True, True]])
    out = masked_cross_entropy(lg, TARGETS, keep).data
    np.testing.assert_allclose(out, by_hand(lg.data, TARGETS, keep), atol=1e-9)
    row0 = by_hand(lg.data[:1], TARGETS[:1], keep[:1])
    row1 = by_hand(lg.data[1:], TARGETS[1:], keep[1:])
    assert abs(out - (row0 + row1) / 2) > 1e-3


def test_extra_padding_columns_do_not_change_the_loss():
    lg = logits_of(6)
    short = masked_cross_entropy(lg, TARGETS, KEEP).data
    more_lg = np.concatenate([lg.data, np.random.default_rng(9).normal(size=(2, 2, 5))], axis=1)
    more_t = np.concatenate([TARGETS, np.zeros((2, 2), dtype=int)], axis=1)
    more_k = np.concatenate([KEEP, np.zeros((2, 2), dtype=bool)], axis=1)
    longer = masked_cross_entropy(Tensor(more_lg), more_t, more_k).data
    np.testing.assert_allclose(short, longer, atol=1e-12)


def test_a_fully_padded_row_adds_nothing():
    lg = logits_of(7)
    keep = np.array([[True, True, True], [False, False, False]])
    out = masked_cross_entropy(lg, TARGETS, keep).data
    alone = masked_cross_entropy(Tensor(lg.data[:1]), TARGETS[:1], keep[:1]).data
    np.testing.assert_allclose(out, alone, atol=1e-12)


def test_padding_cells_get_exactly_zero_gradient():
    lg = logits_of(8)
    masked_cross_entropy(lg, TARGETS, KEEP).backward()
    assert np.all(lg.grad[1, 2] == 0)
    assert np.abs(lg.grad[0, 0]).max() > 1e-6


def test_real_cell_gradient_is_probabilities_minus_one_hot_over_real_count():
    lg = logits_of(8)
    masked_cross_entropy(lg, TARGETS, KEEP).backward()
    z = np.exp(lg.data[0, 1] - lg.data[0, 1].max())
    p = z / z.sum()
    one_hot = np.eye(5)[TARGETS[0, 1]]
    np.testing.assert_allclose(lg.grad[0, 1], (p - one_hot) / 5, atol=1e-9)


def test_gradient_matches_measured_slopes():
    lg = logits_of(9)
    err = gradcheck(lambda t: masked_cross_entropy(t, TARGETS, KEEP), [lg])
    assert err < 1e-5


def test_big_scores_stay_finite():
    lg = Tensor(np.full((2, 3, 5), 1000.0))
    lg.data[0, 0, 1] = 1005.0
    out = masked_cross_entropy(lg, TARGETS, KEEP)
    assert np.isfinite(out.data)
    out.backward()
    assert np.isfinite(lg.grad).all()


def test_inputs_are_not_changed():
    lg = logits_of(1)
    before = lg.data.copy()
    t, k = TARGETS.copy(), KEEP.copy()
    masked_cross_entropy(lg, t, k)
    np.testing.assert_array_equal(lg.data, before)
    assert t.tolist() == [[1, 4, 0], [2, 3, 3]]
    assert k.tolist() == [[True, True, True], [True, True, False]]


def test_logits_must_be_3d():
    with pytest.raises(ValueError):
        masked_cross_entropy(Tensor(np.zeros((6, 5))), TARGETS.reshape(6), KEEP.reshape(6))


def test_targets_must_have_shape_batch_words():
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), TARGETS[:, :2], KEEP)
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), TARGETS.reshape(6), KEEP)


def test_keep_must_have_shape_batch_words():
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), TARGETS, KEEP[:, :2])
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), TARGETS, KEEP.reshape(6))


def test_keep_must_be_bool():
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), TARGETS, KEEP.astype(int))


def test_keep_with_no_real_cell_raises():
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), TARGETS, np.zeros((2, 3), dtype=bool))


def test_target_out_of_range_raises():
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), np.array([[1, 5, 0], [2, 3, 3]]), KEEP)
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), np.array([[1, -1, 0], [2, 3, 3]]), KEEP)


def test_target_out_of_range_raises_even_in_a_padding_cell():
    with pytest.raises(ValueError):
        masked_cross_entropy(logits_of(1), np.array([[1, 4, 0], [2, 3, 9]]), KEEP)


def test_loss_through_a_whole_model_reaches_every_parameter():
    from tinyllm.nn.transformer import Transformer

    rng = np.random.default_rng(0)
    m = Transformer(12, 8, 2, 1, rng=rng)
    src = rng.integers(1, 12, size=(2, 4))
    src_keep = np.array([[True] * 4, [True, True, False, False]])
    tgt_in = rng.integers(1, 12, size=(2, 3))
    labels = rng.integers(1, 12, size=(2, 3))
    keep = np.array([[True, True, True], [True, True, False]])
    masked_cross_entropy(m(src, tgt_in, src_keep), labels, keep).backward()
    for p in m.parameters():
        assert p.grad is not None and p.grad.any()
