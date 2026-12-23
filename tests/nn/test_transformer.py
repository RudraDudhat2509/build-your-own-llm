import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.loss import cross_entropy
from tinyllm.nn.decoder import Decoder
from tinyllm.nn.encoder import Encoder
from tinyllm.nn.linear import Linear
from tinyllm.nn.transformer import Transformer


def small(seed=0, layers=2, rope=True, vocab=10, dim=8, heads=2):
    return Transformer(vocab, dim, heads, layers, rng=np.random.default_rng(seed), rope=rope)


def ids_of(seed, batch=2, words=5, vocab=10):
    return np.random.default_rng(seed).integers(0, vocab, size=(batch, words))


def test_transformer_make_parts():
    m = small()
    assert isinstance(m.encoder, Encoder)
    assert isinstance(m.decoder, Decoder)
    assert isinstance(m.out, Linear)
    assert m.out.weight.shape == (8, 10)


def test_transformer_make_both_halves_share_the_settings():
    m = Transformer(10, 8, 2, 3, hidden=20, rng=np.random.default_rng(0))
    assert len(m.encoder.blocks) == 3 and len(m.decoder.blocks) == 3
    assert m.encoder.blocks[0].ffn.w1.weight.shape == (8, 20)
    assert m.decoder.blocks[0].ffn.w1.weight.shape == (8, 20)


def test_transformer_make_default_has_rope_on_in_both_halves():
    m = Transformer(10, 8, 2, 2, rng=np.random.default_rng(0))
    assert all(b.attn.rope is True for b in m.encoder.blocks)
    assert all(b.self_attn.rope is True for b in m.decoder.blocks)


def test_transformer_make_rope_off_reaches_both_halves():
    m = small(rope=False)
    assert all(b.attn.rope is False for b in m.encoder.blocks)
    assert all(b.self_attn.rope is False for b in m.decoder.blocks)


def test_transformer_make_halves_start_different():
    m = small()
    assert not np.array_equal(m.encoder.embed.weight.data, m.decoder.embed.weight.data)
    assert not np.array_equal(
        m.encoder.blocks[0].ffn.w1.weight.data, m.decoder.blocks[0].ffn.w1.weight.data
    )


def test_transformer_make_zero_layers_raises():
    with pytest.raises(ValueError):
        Transformer(10, 8, 2, 0)


def test_transformer_make_same_seed_same_weights():
    a, b = small(seed=4), small(seed=4)
    for p, q in zip(a.parameters(), b.parameters()):
        assert np.array_equal(p.data, q.data)


def test_transformer_parameters_count_and_order():
    m = small(layers=2)
    ps = m.parameters()
    enc, dec = m.encoder.parameters(), m.decoder.parameters()
    assert len(ps) == len(enc) + len(dec) + 2
    assert ps[0] is m.encoder.embed.weight
    assert ps[len(enc)] is m.decoder.embed.weight
    assert ps[-2] is m.out.weight
    assert ps[-1] is m.out.bias


def test_transformer_output_shape():
    assert small()(ids_of(1), ids_of(2)).shape == (2, 5, 10)


def test_transformer_input_and_output_sentences_may_differ_in_length():
    m = small()
    assert m(ids_of(1, words=3), ids_of(2, words=7)).shape == (2, 7, 10)
    assert m(ids_of(1, words=9), ids_of(2, words=2)).shape == (2, 2, 10)


def test_transformer_output_is_raw_scores_not_probabilities():
    out = small()(ids_of(1), ids_of(2)).data
    assert not np.allclose(out.sum(axis=-1), 1.0)
    assert (out < 0).any()


def test_transformer_matches_doing_the_steps_by_hand():
    m = small(seed=2)
    src, tgt = ids_of(3), ids_of(4)
    by_hand = m.out(m.decoder(tgt, m.encoder(src)))
    np.testing.assert_allclose(m(src, tgt).data, by_hand.data, atol=1e-12)


def test_transformer_a_different_input_sentence_changes_every_position():
    m = small()
    tgt = ids_of(2)
    a, b = m(ids_of(1), tgt).data, m(ids_of(7), tgt).data
    assert all(not np.allclose(a[:, t], b[:, t]) for t in range(5))


def test_transformer_future_output_words_do_not_change_the_past():
    m = small(layers=3)
    src = ids_of(1, batch=1)
    a = m(src, np.array([[1, 2, 3, 4, 5]])).data
    b = m(src, np.array([[1, 2, 3, 9, 8]])).data
    np.testing.assert_allclose(a[:, :3], b[:, :3], atol=1e-9)
    assert not np.allclose(a[:, 3:], b[:, 3:])


def test_transformer_word_number_outside_vocab_raises_in_either_sentence():
    m = small(vocab=10)
    with pytest.raises(ValueError):
        m(np.array([[1, 10]]), np.array([[1, 2]]))
    with pytest.raises(ValueError):
        m(np.array([[1, 2]]), np.array([[-1, 2]]))


def test_transformer_blame_matches_measured_slopes():
    m = Transformer(5, 4, 2, 1, rng=np.random.default_rng(0))
    src, tgt = np.array([[0, 3, 1], [4, 2, 2]]), np.array([[1, 1], [2, 4]])
    mix = np.random.default_rng(1).normal(size=(2, 2, 5))
    err = gradcheck(lambda *_: (m(src, tgt) * mix).sum(), m.parameters())
    assert err < 1e-5


def test_transformer_every_parameter_gets_a_gradient_including_the_encoder():
    m = small(layers=2)
    mix = np.random.default_rng(1).normal(size=(2, 5, 10))
    for p in m.parameters():
        p.zero_grad()
    (m(ids_of(1), ids_of(2)) * mix).sum().backward()
    assert all(np.any(p.grad != 0) for p in m.parameters())


def test_transformer_overfits_a_few_examples():
    # copy task: the output sentence is the input sentence, shifted by a start word (0)
    vocab = 8
    m = Transformer(vocab, 16, 2, 1, rng=np.random.default_rng(0))
    src = np.random.default_rng(1).integers(1, vocab, size=(4, 4))
    full = np.concatenate([np.zeros((4, 1), dtype=int), src], axis=1)
    tgt_in, labels = full[:, :-1], full[:, 1:]
    first = None
    for _ in range(150):
        for p in m.parameters():
            p.zero_grad()
        loss = cross_entropy(m(src, tgt_in).reshape(-1, vocab), labels.reshape(-1))
        loss.backward()
        first = float(loss.data) if first is None else first
        for p in m.parameters():
            p.data = p.data - 0.1 * p.grad
    assert float(loss.data) < 0.1 * first
    assert float(loss.data) < 0.1
    guesses = m(src, tgt_in).data.argmax(axis=-1)
    assert (guesses == labels).all()
