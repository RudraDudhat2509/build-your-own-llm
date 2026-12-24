import numpy as np
import pytest

from tinyllm.data.batch import pad_batch

PAD = 0


def test_batch_lesson_numbers():
    ids, keep = pad_batch([[5, 6, 7], [8], [9, 4]], PAD)
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0], [9, 4, 0]]
    assert keep.tolist() == [[True, True, True], [True, False, False], [True, True, False]]


def test_batch_shape_is_count_by_longest():
    ids, keep = pad_batch([[1, 2], [3, 4, 5, 6], [7]], 99)
    assert ids.shape == keep.shape == (3, 4)


def test_batch_pad_id_fills_the_gaps():
    ids, _ = pad_batch([[1], [2, 3, 4]], 77)
    assert ids.tolist() == [[1, 77, 77], [2, 3, 4]]


def test_batch_same_length_means_no_padding():
    ids, keep = pad_batch([[1, 2], [3, 4]], PAD)
    assert ids.tolist() == [[1, 2], [3, 4]]
    assert keep.all()


def test_batch_one_sequence():
    ids, keep = pad_batch([[4, 5, 6]], PAD)
    assert ids.tolist() == [[4, 5, 6]] and keep.tolist() == [[True, True, True]]


def test_batch_real_ids_sit_at_the_left_in_order():
    ids, keep = pad_batch([[3, 1, 2], [9]], 50)
    assert ids[0].tolist() == [3, 1, 2]
    assert ids[1, 0] == 9


def test_batch_keep_counts_match_the_lengths():
    seqs = [[1, 2, 3], [4], [5, 6]]
    _, keep = pad_batch(seqs, 9)
    assert keep.sum(axis=1).tolist() == [3, 1, 2]


def test_batch_keep_is_true_for_real_ids_even_when_pad_id_is_a_normal_looking_number():
    ids, keep = pad_batch([[1, 2], [3]], 5)
    assert keep.tolist() == [[True, True], [True, False]]
    assert ids.tolist() == [[1, 2], [3, 5]]


def test_batch_dtypes():
    ids, keep = pad_batch([[1, 2], [3]], PAD)
    assert ids.dtype == np.int64
    assert keep.dtype == np.bool_


def test_batch_ids_can_feed_an_embedding_lookup():
    table = np.arange(20).reshape(10, 2)
    ids, _ = pad_batch([[1, 2], [3]], 0)
    assert table[ids].shape == (2, 2, 2)


def test_batch_does_not_change_the_lists_it_was_given():
    seqs = [[1, 2, 3], [4]]
    pad_batch(seqs, 9)
    assert seqs == [[1, 2, 3], [4]]


def test_batch_changing_the_output_does_not_change_the_input_lists():
    seqs = [[1, 2], [3, 4]]
    ids, _ = pad_batch(seqs, 9)
    ids[0, 0] = 99
    assert seqs == [[1, 2], [3, 4]]


def test_batch_two_calls_do_not_share_state():
    a, _ = pad_batch([[1, 2, 3]], 0)
    b, _ = pad_batch([[7]], 0)
    assert a.tolist() == [[1, 2, 3]] and b.tolist() == [[7]]


def test_batch_zero_is_a_valid_pad_id_and_a_valid_real_id_elsewhere():
    ids, keep = pad_batch([[1, 2], [3]], 0)
    assert ids.tolist() == [[1, 2], [3, 0]]


def test_batch_empty_batch_raises():
    with pytest.raises(ValueError):
        pad_batch([], PAD)


def test_batch_an_empty_sequence_raises():
    with pytest.raises(ValueError):
        pad_batch([[1, 2], []], PAD)


def test_batch_negative_pad_id_raises():
    with pytest.raises(ValueError):
        pad_batch([[1, 2]], -1)


def test_batch_pad_id_inside_a_sequence_raises():
    with pytest.raises(ValueError):
        pad_batch([[1, 5, 2]], 5)
    with pytest.raises(ValueError):
        pad_batch([[1], [2, 5]], 5)
