import numpy as np
import pytest

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.transformer import Transformer


def make(rope=True, n_layers=2, seed=0):
    return Transformer(20, 8, 2, n_layers, rng=np.random.default_rng(seed), rope=rope)


def ids(seed, batch, words):
    return np.random.default_rng(seed).integers(1, 20, size=(batch, words))


def test_src_keep_keeps_the_shape():
    m = make()
    keep = np.array([[True] * 5, [True, True, True, False, False]])
    assert m(ids(1, 2, 5), ids(2, 2, 4), keep).shape == (2, 4, 20)


def test_no_src_keep_is_the_same_as_before():
    m = make()
    s, t = ids(1, 2, 5), ids(2, 2, 4)
    np.testing.assert_allclose(m(s, t).data, m(s, t, None).data, atol=1e-12)


def test_all_true_src_keep_is_the_same_as_none():
    m = make()
    s, t = ids(1, 2, 5), ids(2, 2, 4)
    np.testing.assert_allclose(
        m(s, t, np.ones((2, 5), dtype=bool)).data, m(s, t).data, atol=1e-9
    )


def test_padded_source_gives_the_same_scores_as_the_short_source():
    m = make()
    s = ids(1, 1, 5)
    t = ids(2, 1, 4)
    keep = np.array([[True, True, True, False, False]])
    padded = m(s, t, keep).data
    short = m(s[:, :3], t).data
    np.testing.assert_allclose(padded, short, atol=1e-9)


def test_without_src_keep_padding_changes_the_scores():
    m = make()
    s, t = ids(1, 1, 5), ids(2, 1, 4)
    short = m(s[:, :3], t).data
    assert np.abs(m(s, t).data - short).max() > 1e-3


def test_what_sits_in_the_padding_cells_does_not_matter():
    m = make()
    s, t = ids(1, 1, 5), ids(2, 1, 4)
    keep = np.array([[True, True, True, False, False]])
    other = s.copy()
    other[:, 3:] = [[7, 11]]
    np.testing.assert_allclose(m(s, t, keep).data, m(other, t, keep).data, atol=1e-9)


def test_each_row_uses_its_own_keep():
    m = make()
    s, t = ids(1, 2, 5), ids(2, 2, 4)
    keep = np.array([[True] * 5, [True, True, False, False, False]])
    both = m(s, t, keep).data
    row0 = m(s[:1], t[:1]).data
    row1 = m(s[1:, :2], t[1:]).data
    np.testing.assert_allclose(both[0], row0[0], atol=1e-9)
    np.testing.assert_allclose(both[1], row1[0], atol=1e-9)


def test_the_encoder_gets_the_mask_too():
    # if only the decoder got it, padding would still change the encoder's
    # real-word outputs and so the scores
    m = make(n_layers=2)
    s, t = ids(1, 1, 5), ids(2, 1, 4)
    keep = np.array([[True, True, True, False, False]])
    enc_masked = m.encoder(s, mask=None).data[:, :3, :]
    enc_short = m.encoder(s[:, :3]).data
    assert np.abs(enc_masked - enc_short).max() > 1e-3  # padding does leak without a mask
    np.testing.assert_allclose(m(s, t, keep).data, m(s[:, :3], t).data, atol=1e-9)


def test_src_keep_works_with_rope_off():
    m = make(rope=False)
    s, t = ids(1, 1, 5), ids(2, 1, 4)
    keep = np.array([[True, True, True, False, False]])
    np.testing.assert_allclose(m(s, t, keep).data, m(s[:, :3], t).data, atol=1e-9)


def test_padding_only_words_get_no_blame_in_the_encoder_embedding():
    m = make()
    s = np.array([[3, 4, 5, 9, 9]])
    t = ids(2, 1, 4)
    keep = np.array([[True, True, True, False, False]])
    mix = Tensor(np.random.default_rng(5).normal(size=(1, 4, 20)))
    (m(s, t, keep) * mix).sum().backward()
    emb = m.encoder.embed.parameters()[0].grad
    assert np.abs(emb[9]).max() < 1e-9
    assert np.abs(emb[3]).max() > 1e-6


def test_src_keep_is_not_changed_by_the_call():
    m = make()
    keep = np.array([[True, True, True, False, False]])
    m(ids(1, 1, 5), ids(2, 1, 4), keep)
    assert keep.tolist() == [[True, True, True, False, False]]


def test_bad_src_keep_raises():
    m = make()
    s, t = ids(1, 2, 5), ids(2, 2, 4)
    with pytest.raises(ValueError):
        m(s, t, np.zeros((2, 5), dtype=bool))
    with pytest.raises(ValueError):
        m(s, t, np.ones((2, 5), dtype=int))
    with pytest.raises(ValueError):
        m(s, t, np.ones((5,), dtype=bool))


def test_src_keep_can_be_given_by_name():
    m = make()
    s, t = ids(1, 1, 5), ids(2, 1, 4)
    keep = np.array([[True, True, True, False, False]])
    np.testing.assert_allclose(m(s, t, src_keep=keep).data, m(s, t, keep).data, atol=1e-12)
