import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.nn.blocks import EncoderBlock
from tinyllm.nn.embedding import Embedding
from tinyllm.nn.encoder import Encoder
from tinyllm.nn.layernorm import LayerNorm
from tinyllm.nn.mask import causal_mask


def small(seed=0, layers=2, rope=True, vocab=10, dim=8, heads=2):
    return Encoder(vocab, dim, heads, layers, rng=np.random.default_rng(seed), rope=rope)


def ids_of(seed, batch=2, words=5, vocab=10):
    return np.random.default_rng(seed).integers(0, vocab, size=(batch, words))


def test_encoder_make_parts():
    e = small()
    assert isinstance(e.embed, Embedding)
    assert isinstance(e.norm, LayerNorm)
    assert len(e.blocks) == 2
    assert all(isinstance(b, EncoderBlock) for b in e.blocks)


def test_encoder_make_default_has_rope_on_in_every_block():
    e = Encoder(10, 8, 2, 3, rng=np.random.default_rng(0))
    assert all(b.attn.rope is True for b in e.blocks)


def test_encoder_make_rope_off_reaches_every_block():
    assert all(b.attn.rope is False for b in small(rope=False, layers=3).blocks)


def test_encoder_make_blocks_start_different():
    e = small(layers=3)
    assert not np.array_equal(e.blocks[0].attn.wq.weight.data, e.blocks[1].attn.wq.weight.data)
    assert not np.array_equal(e.blocks[1].ffn.w1.weight.data, e.blocks[2].ffn.w1.weight.data)


def test_encoder_make_zero_layers_raises():
    with pytest.raises(ValueError):
        Encoder(10, 8, 2, 0)


def test_encoder_make_same_seed_same_weights():
    a, b = small(seed=4), small(seed=4)
    for p, q in zip(a.parameters(), b.parameters()):
        assert np.array_equal(p.data, q.data)


def test_encoder_make_hidden_width_reaches_the_blocks():
    e = Encoder(10, 8, 2, 2, hidden=20, rng=np.random.default_rng(0))
    assert e.blocks[0].ffn.w1.weight.shape == (8, 20)


def test_encoder_parameters_count_and_order():
    e = small(layers=3)
    ps = e.parameters()
    assert len(ps) == 1 + 3 * 16 + 2
    assert ps[0] is e.embed.weight
    assert ps[1] is e.blocks[0].parameters()[0]
    assert ps[-2] is e.norm.parameters()[0]
    assert ps[-1] is e.norm.parameters()[1]


def test_encoder_output_shape():
    assert small()(ids_of(1)).shape == (2, 5, 8)


def test_encoder_output_rows_are_normalised():
    out = small()(ids_of(1)).data
    np.testing.assert_allclose(out.mean(axis=-1), 0.0, atol=1e-9)
    np.testing.assert_allclose(out.std(axis=-1), 1.0, atol=1e-3)


def test_encoder_matches_doing_the_steps_by_hand():
    e = small(seed=2, layers=3)
    ids = ids_of(3)
    x = e.embed(ids)
    for b in e.blocks:
        x = b(x)
    np.testing.assert_allclose(e(ids).data, e.norm(x).data, atol=1e-12)


def test_encoder_different_words_give_different_vectors():
    e = small()
    a = e(np.array([[1, 2, 3]])).data
    b = e(np.array([[1, 2, 4]])).data
    assert not np.allclose(a, b)


def test_encoder_with_rope_knows_word_order():
    e = small()
    ids = np.array([[1, 2, 3, 4, 5]])
    perm = [3, 0, 4, 1, 2]
    assert not np.allclose(e(ids[:, perm]).data, e(ids).data[:, perm])


def test_encoder_without_rope_only_shuffles_rows():
    e = small(rope=False)
    ids = np.array([[1, 2, 3, 4, 5]])
    perm = [3, 0, 4, 1, 2]
    np.testing.assert_allclose(e(ids[:, perm]).data, e(ids).data[:, perm], atol=1e-9)


def test_encoder_mask_reaches_every_block():
    # with 3 layers, a leak in any single layer lets the future change the past
    e = small(layers=3)
    ids = np.array([[1, 2, 3, 4, 5]])
    ids2 = np.array([[1, 2, 3, 9, 8]])
    m = causal_mask(5)
    a, b = e(ids, mask=m).data, e(ids2, mask=m).data
    np.testing.assert_allclose(a[:, :3], b[:, :3], atol=1e-9)
    assert not np.allclose(a[:, 3:], b[:, 3:])


def test_encoder_without_mask_the_future_does_change_the_past():
    e = small(layers=3)
    a = e(np.array([[1, 2, 3, 4, 5]])).data
    b = e(np.array([[1, 2, 3, 9, 8]])).data
    assert not np.allclose(a[:, :3], b[:, :3])


def test_encoder_word_number_outside_vocab_raises():
    with pytest.raises(ValueError):
        small(vocab=10)(np.array([[1, 10]]))
    with pytest.raises(ValueError):
        small(vocab=10)(np.array([[-1, 2]]))


def test_encoder_single_word_and_single_sentence_work():
    assert small()(np.array([[3]])).shape == (1, 1, 8)


def test_encoder_blame_matches_measured_slopes():
    e = Encoder(5, 4, 2, 2, rng=np.random.default_rng(0))
    ids = np.array([[0, 3, 1], [4, 2, 2]])
    mix = np.random.default_rng(1).normal(size=(2, 3, 4))
    err = gradcheck(lambda *_: (e(ids) * mix).sum(), e.parameters())
    assert err < 1e-5


def test_encoder_every_parameter_gets_a_gradient():
    e = small(layers=2)
    mix = np.random.default_rng(1).normal(size=(2, 5, 8))
    for p in e.parameters():
        p.zero_grad()
    (e(ids_of(1)) * mix).sum().backward()
    assert all(np.any(p.grad != 0) for p in e.parameters() if p is not e.embed.weight)
    assert np.any(e.embed.weight.grad != 0)
