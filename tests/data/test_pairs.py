import pytest

from tinyllm.data.pairs import make_pair

BOS, EOS = 270, 271


def test_pairs_lesson_numbers():
    assert make_pair([264, 46], BOS, EOS) == ([270, 264, 46], [264, 46, 271])


def test_pairs_one_word_reply():
    assert make_pair([5], BOS, EOS) == ([270, 5], [5, 271])


def test_pairs_empty_reply_is_just_the_markers():
    assert make_pair([], BOS, EOS) == ([270], [271])


def test_pairs_both_lists_have_the_same_length():
    for n in range(0, 6):
        a, b = make_pair(list(range(n)), BOS, EOS)
        assert len(a) == len(b) == n + 1


def test_pairs_labels_are_the_input_moved_one_step_left():
    a, b = make_pair([7, 8, 9, 10], BOS, EOS)
    assert a[1:] == b[:-1]


def test_pairs_input_starts_with_bos_and_labels_end_with_eos():
    a, b = make_pair([7, 8], BOS, EOS)
    assert a[0] == BOS and b[-1] == EOS
    assert EOS not in a and BOS not in b


def test_pairs_marker_ids_can_be_small_numbers():
    assert make_pair([1, 2], 0, 3) == ([0, 1, 2], [1, 2, 3])


def test_pairs_returns_plain_lists():
    a, b = make_pair([1, 2], BOS, EOS)
    assert isinstance(a, list) and isinstance(b, list)


def test_pairs_does_not_change_the_reply_it_was_given():
    reply = [1, 2, 3]
    make_pair(reply, BOS, EOS)
    assert reply == [1, 2, 3]


def test_pairs_output_lists_are_independent_of_each_other_and_of_the_reply():
    reply = [1, 2, 3]
    a, b = make_pair(reply, BOS, EOS)
    a[1] = 99
    b[0] = 98
    assert reply == [1, 2, 3]
    assert a[1] == 99 and b[0] == 98 and b[1:3] == [2, 3]


def test_pairs_same_markers_raise():
    with pytest.raises(ValueError):
        make_pair([1, 2], 5, 5)


def test_pairs_a_marker_inside_the_reply_raises():
    with pytest.raises(ValueError):
        make_pair([1, BOS, 2], BOS, EOS)
    with pytest.raises(ValueError):
        make_pair([1, EOS], BOS, EOS)


def test_pairs_negative_ids_raise():
    with pytest.raises(ValueError):
        make_pair([1, -2], BOS, EOS)
    with pytest.raises(ValueError):
        make_pair([1], -1, EOS)
    with pytest.raises(ValueError):
        make_pair([1], BOS, -1)


def test_pairs_zero_is_a_valid_id():
    assert make_pair([0, 1], 2, 3) == ([2, 0, 1], [0, 1, 3])
