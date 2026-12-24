import pytest

from tinyllm.tokenizer.special import decode_with_specials

SPECIAL = {"<bos>": 100, "<eos>": 101, "<say>": 102}


def fake_decode(ids):
    """Letters a, b, c for ids 0, 1, 2; a run is joined with dashes, so a run decoded id by id looks different."""
    assert len(ids) > 0, "decode was given an empty run"
    assert not any(i in (100, 101, 102) for i in ids), "decode was given a marker id"
    return "-".join(chr(97 + i) for i in ids)


def test_decode_special_lesson_numbers():
    assert decode_with_specials([100, 0, 1, 2, 102, 3, 101], fake_decode, SPECIAL) == (
        "<bos>a-b-c<say>d<eos>"
    )


def test_decode_special_plain_text_only():
    assert decode_with_specials([0, 1, 2], fake_decode, SPECIAL) == "a-b-c"


def test_decode_special_markers_only():
    assert decode_with_specials([100, 102, 101], fake_decode, SPECIAL) == "<bos><say><eos>"


def test_decode_special_empty_gives_empty_string():
    assert decode_with_specials([], fake_decode, SPECIAL) == ""


def test_decode_special_a_run_is_decoded_together_not_one_id_at_a_time():
    assert decode_with_specials([0, 1], fake_decode, SPECIAL) == "a-b"


def test_decode_special_text_before_the_first_marker():
    assert decode_with_specials([0, 1, 100], fake_decode, SPECIAL) == "a-b<bos>"


def test_decode_special_text_after_the_last_marker():
    assert decode_with_specials([100, 0, 1], fake_decode, SPECIAL) == "<bos>a-b"


def test_decode_special_two_markers_in_a_row_never_decode_an_empty_run():
    assert decode_with_specials([0, 100, 101, 1], fake_decode, SPECIAL) == "a<bos><eos>b"


def test_decode_special_same_marker_twice():
    assert decode_with_specials([102, 0, 102], fake_decode, SPECIAL) == "<say>a<say>"


def test_decode_special_each_run_is_decoded_separately():
    calls = []

    def spy(ids):
        calls.append(list(ids))
        return "x"

    decode_with_specials([0, 1, 100, 2, 101, 3, 4], spy, SPECIAL)
    assert calls == [[0, 1], [2], [3, 4]]


def test_decode_special_no_special_ids_means_everything_is_text():
    assert decode_with_specials([0, 1], fake_decode, {}) == "a-b"


def test_decode_special_does_not_change_the_list_it_was_given():
    ids = [100, 0, 1, 101]
    decode_with_specials(ids, fake_decode, SPECIAL)
    assert ids == [100, 0, 1, 101]


def test_decode_special_does_not_change_the_dict_it_was_given():
    sp = {"<bos>": 100, "<eos>": 101, "<say>": 102}
    decode_with_specials([100, 0], fake_decode, sp)
    assert sp == {"<bos>": 100, "<eos>": 101, "<say>": 102}


def test_decode_special_two_names_sharing_an_id_raises():
    with pytest.raises(ValueError):
        decode_with_specials([0], fake_decode, {"<a>": 100, "<b>": 100})


def test_decode_special_ids_below_the_markers_keep_going_to_decode():
    # id 99 is not a marker here, so it is ordinary text and must reach decode
    seen = []

    def spy(ids):
        seen.append(list(ids))
        return "t"

    decode_with_specials([99, 100], spy, SPECIAL)
    assert seen == [[99]]
