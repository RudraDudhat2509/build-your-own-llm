import numpy as np
import pytest

from tinyllm.nn.encoder import Encoder
from tinyllm.nn.mask import key_mask


def test_key_mask_lesson_numbers():
    keep = np.array([[True, True, True, False, False], [True, True, True, True, True]])
    m = key_mask(keep)
    assert m.shape == (2, 1, 1, 5)
    assert m[0, 0, 0].tolist() == [True, True, True, False, False]
    assert m[1, 0, 0].tolist() == [True] * 5


def test_key_mask_shape_adds_two_axes_in_the_middle():
    assert key_mask(np.ones((3, 7), dtype=bool)).shape == (3, 1, 1, 7)


def test_key_mask_keeps_every_value_in_place():
    keep = np.random.default_rng(0).random((4, 6)) > 0.3
    keep[:, 0] = True
    np.testing.assert_array_equal(key_mask(keep)[:, 0, 0, :], keep)


def test_key_mask_dtype_is_bool():
    assert key_mask(np.ones((2, 3), dtype=bool)).dtype == np.bool_


def test_key_mask_single_sentence_single_word():
    assert key_mask(np.array([[True]])).shape == (1, 1, 1, 1)


def test_key_mask_is_a_new_array_not_a_view_of_keep():
    keep = np.array([[True, True, False]])
    m = key_mask(keep)
    m[0, 0, 0, 0] = False
    assert keep.tolist() == [[True, True, False]]


def test_key_mask_does_not_change_keep():
    keep = np.array([[True, False], [True, True]])
    key_mask(keep)
    assert keep.tolist() == [[True, False], [True, True]]


def test_key_mask_not_two_dimensional_raises():
    with pytest.raises(ValueError):
        key_mask(np.array([True, True, False]))
    with pytest.raises(ValueError):
        key_mask(np.ones((2, 3, 4), dtype=bool))


def test_key_mask_not_bool_raises():
    with pytest.raises(ValueError):
        key_mask(np.array([[1, 1, 0]]))
    with pytest.raises(ValueError):
        key_mask(np.array([[1.0, 1.0, 0.0]]))


def test_key_mask_a_row_with_nothing_real_raises():
    with pytest.raises(ValueError):
        key_mask(np.array([[True, False], [False, False]]))


def test_key_mask_padding_no_longer_changes_the_real_words():
    # the proof this exists for: real words with padding and the mask equal real words alone
    e = Encoder(10, 8, 2, 2, rng=np.random.default_rng(0))
    alone = e(np.array([[1, 2, 3]])).data[0]
    ids = np.array([[1, 2, 3, 9, 9], [4, 5, 6, 7, 8]])
    keep = np.array([[True, True, True, False, False], [True] * 5])
    out = e(ids, mask=key_mask(keep)).data
    np.testing.assert_allclose(out[0, :3], alone, atol=1e-9)


def test_key_mask_without_it_padding_does_change_the_real_words():
    e = Encoder(10, 8, 2, 2, rng=np.random.default_rng(0))
    alone = e(np.array([[1, 2, 3]])).data[0]
    out = e(np.array([[1, 2, 3, 9, 9]])).data[0]
    assert not np.allclose(out[:3], alone)


def test_key_mask_a_full_row_next_to_a_padded_row_is_untouched():
    e = Encoder(10, 8, 2, 2, rng=np.random.default_rng(0))
    full = e(np.array([[4, 5, 6, 7, 8]])).data[0]
    ids = np.array([[1, 2, 3, 9, 9], [4, 5, 6, 7, 8]])
    keep = np.array([[True, True, True, False, False], [True] * 5])
    np.testing.assert_allclose(e(ids, mask=key_mask(keep)).data[1], full, atol=1e-9)
