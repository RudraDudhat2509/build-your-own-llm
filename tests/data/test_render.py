import pytest

from tinyllm.data.render import render_turns

SPECIAL = {"<user>": 300, "<say>": 301, "<call>": 302}


def fake_encode(text):
    """One id per character: its code. Text can never produce an id of 300 or more."""
    return [ord(c) for c in text]


def test_render_lesson_numbers():
    turns = [("<user>", "hi"), ("<say>", "ok")]
    assert render_turns(turns, fake_encode, SPECIAL) == [300, 104, 105, 301, 111, 107]


def test_render_one_turn():
    assert render_turns([("<say>", "a")], fake_encode, SPECIAL) == [301, 97]


def test_render_empty_turns_gives_empty_list():
    assert render_turns([], fake_encode, SPECIAL) == []


def test_render_empty_text_is_just_the_marker():
    assert render_turns([("<user>", "")], fake_encode, SPECIAL) == [300]


def test_render_marker_comes_before_its_text():
    out = render_turns([("<call>", "xy")], fake_encode, SPECIAL)
    assert out[0] == 302 and out[1:] == [120, 121]


def test_render_turns_keep_the_order_given():
    turns = [("<say>", "b"), ("<user>", "a")]
    assert render_turns(turns, fake_encode, SPECIAL) == [301, 98, 300, 97]


def test_render_same_marker_twice():
    turns = [("<user>", "a"), ("<user>", "b")]
    assert render_turns(turns, fake_encode, SPECIAL) == [300, 97, 300, 98]


def test_render_each_text_is_encoded_on_its_own():
    seen = []

    def spy(text):
        seen.append(text)
        return [1]

    render_turns([("<user>", "one"), ("<say>", "two")], spy, SPECIAL)
    assert seen == ["one", "two"]


def test_render_marker_words_typed_inside_text_stay_plain_text():
    # a user typing the marker is just characters: no id 300, 301 or 302 may appear
    out = render_turns([("<user>", "<call> <say>")], fake_encode, SPECIAL)
    assert out[0] == 300
    assert out[1:] == [ord(c) for c in "<call> <say>"]
    assert 302 not in out and 301 not in out


def test_render_unknown_marker_raises():
    with pytest.raises(ValueError):
        render_turns([("<nope>", "x")], fake_encode, SPECIAL)


def test_render_unknown_marker_raises_even_after_good_turns():
    with pytest.raises(ValueError):
        render_turns([("<user>", "x"), ("<nope>", "y")], fake_encode, SPECIAL)


def test_render_returns_a_plain_list_of_ints():
    out = render_turns([("<user>", "a")], fake_encode, SPECIAL)
    assert type(out) is list and all(type(i) is int for i in out)


def test_render_does_not_change_what_it_was_given():
    turns = [("<user>", "hi")]
    sp = {"<user>": 300, "<say>": 301, "<call>": 302}
    render_turns(turns, fake_encode, sp)
    assert turns == [("<user>", "hi")]
    assert sp == {"<user>": 300, "<say>": 301, "<call>": 302}


def test_render_two_calls_do_not_share_state():
    a = render_turns([("<user>", "a")], fake_encode, SPECIAL)
    b = render_turns([("<user>", "b")], fake_encode, SPECIAL)
    assert a == [300, 97] and b == [300, 98]
