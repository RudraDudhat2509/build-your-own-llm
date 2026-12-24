import pytest

from tinyllm.tokenizer.special import assign_special_ids


def test_special_lesson_numbers():
    names = ["<bos>", "<eos>", "<user>", "<say>", "<call>"]
    assert assign_special_ids(names, 262) == {
        "<bos>": 262, "<eos>": 263, "<user>": 264, "<say>": 265, "<call>": 266,
    }


def test_special_first_name_gets_first_id():
    assert assign_special_ids(["<a>"], 5) == {"<a>": 5}


def test_special_order_given_is_order_of_ids():
    assert assign_special_ids(["<b>", "<a>"], 10) == {"<b>": 10, "<a>": 11}


def test_special_ids_are_consecutive_and_distinct():
    out = assign_special_ids([f"<t{i}>" for i in range(7)], 300)
    assert sorted(out.values()) == list(range(300, 307))


def test_special_empty_list_gives_empty_dict():
    assert assign_special_ids([], 256) == {}


def test_special_zero_is_a_valid_first_id():
    assert assign_special_ids(["<a>", "<b>"], 0) == {"<a>": 0, "<b>": 1}


def test_special_returns_a_plain_dict_with_ints():
    out = assign_special_ids(["<a>"], 3)
    assert type(out) is dict
    assert all(type(v) is int for v in out.values())


def test_special_does_not_change_the_list_it_was_given():
    names = ["<b>", "<c>", "<a>"]
    assign_special_ids(names, 3)
    assert names == ["<b>", "<c>", "<a>"]


def test_special_negative_first_id_raises():
    with pytest.raises(ValueError):
        assign_special_ids(["<a>"], -1)


def test_special_negative_first_id_raises_even_for_empty_list():
    with pytest.raises(ValueError):
        assign_special_ids([], -1)


def test_special_empty_name_raises():
    with pytest.raises(ValueError):
        assign_special_ids(["<a>", ""], 3)


def test_special_duplicate_name_raises():
    with pytest.raises(ValueError):
        assign_special_ids(["<a>", "<b>", "<a>"], 3)


def test_special_two_calls_do_not_share_state():
    a = assign_special_ids(["<a>"], 3)
    b = assign_special_ids(["<b>"], 9)
    assert a == {"<a>": 3} and b == {"<b>": 9}
