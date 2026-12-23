import numpy as np
import pytest

from tinyllm.engine.gradcheck import gradcheck
from tinyllm.engine.tensor import Tensor
from tinyllm.nn.blocks import DecoderBlock
from tinyllm.nn.decoder import Decoder
from tinyllm.nn.embedding import Embedding
from tinyllm.nn.layernorm import LayerNorm


def small(seed=0, layers=2, rope=True, vocab=10, dim=8, heads=2):
    return Decoder(vocab, dim, heads, layers, rng=np.random.default_rng(seed), rope=rope)


def ids_of(seed, batch=2, words=5, vocab=10):
    return np.random.default_rng(seed).integers(0, vocab, size=(batch, words))


def memory_of(seed, batch=2, words=6, dim=8):
    return Tensor(np.random.default_rng(seed).normal(size=(batch, words, dim)))


def test_decoder_make_parts():
    d = small()
    assert isinstance(d.embed, Embedding)
    assert isinstance(d.norm, LayerNorm)
    assert len(d.blocks) == 2
    assert all(isinstance(b, DecoderBlock) for b in d.blocks)


def test_decoder_make_default_has_rope_on_in_every_self_attention():
    d = Decoder(10, 8, 2, 3, rng=np.random.default_rng(0))
    assert all(b.self_attn.rope is True for b in d.blocks)
    assert all(b.cross_attn.rope is False for b in d.blocks)


def test_decoder_make_rope_off_reaches_every_block():
    assert all(b.self_attn.rope is False for b in small(rope=False, layers=3).blocks)


def test_decoder_make_blocks_start_different():
    d = small(layers=3)
    assert not np.array_equal(d.blocks[0].self_attn.wq.weight.data, d.blocks[1].self_attn.wq.weight.data)
    assert not np.array_equal(d.blocks[1].cross_attn.wk.weight.data, d.blocks[2].cross_attn.wk.weight.data)


def test_decoder_make_zero_layers_raises():
    with pytest.raises(ValueError):
        Decoder(10, 8, 2, 0)


def test_decoder_make_same_seed_same_weights():
    a, b = small(seed=4), small(seed=4)
    for p, q in zip(a.parameters(), b.parameters()):
        assert np.array_equal(p.data, q.data)


def test_decoder_make_hidden_width_reaches_the_blocks():
    d = Decoder(10, 8, 2, 2, hidden=20, rng=np.random.default_rng(0))
    assert d.blocks[0].ffn.w1.weight.shape == (8, 20)


def test_decoder_parameters_count_and_order():
    d = small(layers=3)
    ps = d.parameters()
    assert len(ps) == 1 + 3 * 26 + 2
    assert ps[0] is d.embed.weight
    assert ps[1] is d.blocks[0].parameters()[0]
    assert ps[-2] is d.norm.parameters()[0]
    assert ps[-1] is d.norm.parameters()[1]


def test_decoder_output_shape():
    assert small()(ids_of(1), memory_of(2)).shape == (2, 5, 8)


def test_decoder_memory_may_have_a_different_length():
    d = small()
    assert d(ids_of(1), memory_of(2, words=3)).shape == (2, 5, 8)
    assert d(ids_of(1), memory_of(2, words=9)).shape == (2, 5, 8)


def test_decoder_output_rows_are_normalised():
    out = small()(ids_of(1), memory_of(2)).data
    np.testing.assert_allclose(out.mean(axis=-1), 0.0, atol=1e-9)
    np.testing.assert_allclose(out.std(axis=-1), 1.0, atol=1e-3)


def test_decoder_matches_doing_the_steps_by_hand():
    d = small(seed=2, layers=3)
    ids, mem = ids_of(3), memory_of(4)
    x = d.embed(ids)
    for b in d.blocks:
        x = b(x, mem)
    np.testing.assert_allclose(d(ids, mem).data, d.norm(x).data, atol=1e-12)


def test_decoder_a_different_memory_changes_the_answer():
    d = small(layers=3)
    ids = ids_of(1)
    assert not np.allclose(d(ids, memory_of(2)).data, d(ids, memory_of(3)).data)


def test_decoder_every_block_reads_the_memory():
    # changing memory must change what the LAST block produces, not just the first
    d = small(layers=3)
    ids = ids_of(1)
    m1, m2 = memory_of(2), memory_of(3)
    x1, x2 = d.embed(ids), d.embed(ids)
    for b in d.blocks[:-1]:
        x1, x2 = b(x1, m1), b(x2, m1)
    # the last block alone, given the same input but different memory
    assert not np.allclose(d.blocks[-1](x1, m1).data, d.blocks[-1](x2, m2).data)
    # whole decoder: memory only on the first block would make these equal
    assert not np.allclose(d(ids, m1).data[:, -1], d(ids, m2).data[:, -1])


def test_decoder_memory_row_order_does_not_matter():
    # cross-attention has no RoPE, so the order of the encoder's rows is not used here
    d = small()
    ids = ids_of(1)
    mem = np.random.default_rng(2).normal(size=(2, 6, 8))
    perm = [4, 1, 5, 0, 3, 2]
    np.testing.assert_allclose(
        d(ids, Tensor(mem[:, perm])).data, d(ids, Tensor(mem)).data, atol=1e-9
    )


def test_decoder_future_words_do_not_change_the_past_in_any_layer():
    d = small(layers=3)
    mem = memory_of(2, batch=1)
    a = d(np.array([[1, 2, 3, 4, 5]]), mem).data
    b = d(np.array([[1, 2, 3, 9, 8]]), mem).data
    np.testing.assert_allclose(a[:, :3], b[:, :3], atol=1e-9)
    assert not np.allclose(a[:, 3:], b[:, 3:])


def test_decoder_with_rope_knows_word_order():
    d = small()
    mem = memory_of(2, batch=1)
    # the first word sees only itself, so compare the last word after reordering the first two
    a = d(np.array([[1, 2, 3]]), mem).data[:, -1]
    b = d(np.array([[2, 1, 3]]), mem).data[:, -1]
    assert not np.allclose(a, b)


def test_decoder_word_number_outside_vocab_raises():
    with pytest.raises(ValueError):
        small(vocab=10)(np.array([[1, 10]]), memory_of(2, batch=1))
    with pytest.raises(ValueError):
        small(vocab=10)(np.array([[-1, 2]]), memory_of(2, batch=1))


def test_decoder_single_word_works():
    assert small()(np.array([[3]]), memory_of(2, batch=1)).shape == (1, 1, 8)


def test_decoder_blame_matches_measured_slopes_including_memory():
    d = Decoder(5, 4, 2, 2, rng=np.random.default_rng(0))
    ids = np.array([[0, 3, 1], [4, 2, 2]])
    mem = Tensor(np.random.default_rng(5).normal(size=(2, 4, 4)))
    mix = np.random.default_rng(1).normal(size=(2, 3, 4))
    err = gradcheck(lambda *_: (d(ids, mem) * mix).sum(), d.parameters() + [mem])
    assert err < 1e-5


def test_decoder_every_parameter_gets_a_gradient():
    d = small(layers=2)
    mem = memory_of(2)
    mix = np.random.default_rng(1).normal(size=(2, 5, 8))
    for p in d.parameters():
        p.zero_grad()
    (d(ids_of(1), mem) * mix).sum().backward()
    assert all(np.any(p.grad != 0) for p in d.parameters())
