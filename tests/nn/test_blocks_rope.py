import numpy as np
import pytest

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.blocks import DecoderBlock, EncoderBlock


def data(seed, *shape):
    return np.random.default_rng(seed).normal(size=shape)


def enc(rope, seed=0, dim=8, heads=2):
    return EncoderBlock(dim, heads, rng=np.random.default_rng(seed), rope=rope)


def dec(rope, seed=0, dim=8, heads=2):
    return DecoderBlock(dim, heads, rng=np.random.default_rng(seed), rope=rope)


def test_blocks_rope_default_is_off():
    assert EncoderBlock(8, 2).attn.rope is False
    d = DecoderBlock(8, 2)
    assert d.self_attn.rope is False and d.cross_attn.rope is False


def test_blocks_rope_encoder_passes_it_to_attn():
    assert enc(True).attn.rope is True
    assert enc(False).attn.rope is False


def test_blocks_rope_decoder_turns_self_attention_only():
    d = dec(True)
    assert d.self_attn.rope is True
    assert d.cross_attn.rope is False


def test_blocks_rope_parameter_counts_do_not_change():
    assert len(enc(True).parameters()) == 16
    assert len(dec(True).parameters()) == 26


def test_blocks_rope_odd_head_dim_raises_at_build_time():
    with pytest.raises(ValueError):
        EncoderBlock(6, 2, rope=True)
    with pytest.raises(ValueError):
        DecoderBlock(6, 2, rope=True)


def test_blocks_rope_odd_head_dim_is_fine_when_off():
    EncoderBlock(6, 2)
    DecoderBlock(6, 2)


def test_blocks_rope_encoder_off_matches_old_behaviour():
    x = Tensor(data(1, 2, 5, 8))
    a = enc(False, 3)(x).data
    b = EncoderBlock(8, 2, rng=np.random.default_rng(3))(x).data
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_blocks_rope_encoder_changes_the_answer():
    x = Tensor(data(1, 1, 5, 8))
    assert not np.allclose(enc(True)(x).data, enc(False)(x).data)


def test_blocks_rope_decoder_changes_the_answer():
    x, mem = Tensor(data(1, 1, 4, 8)), Tensor(data(2, 1, 6, 8))
    assert not np.allclose(dec(True)(x, mem).data, dec(False)(x, mem).data)


def test_blocks_rope_encoder_knows_word_order_only_when_on():
    x = data(2, 1, 5, 8)
    perm = [3, 0, 4, 1, 2]
    off, on = enc(False), enc(True)
    np.testing.assert_allclose(
        off(Tensor(x[:, perm])).data, off(Tensor(x)).data[:, perm], atol=1e-9
    )
    assert not np.allclose(on(Tensor(x[:, perm])).data, on(Tensor(x)).data[:, perm])


def test_blocks_rope_decoder_memory_order_still_does_not_matter():
    # cross-attention has no RoPE, so shuffling the encoder's words changes nothing
    x = Tensor(data(1, 1, 4, 8))
    mem = data(2, 1, 6, 8)
    perm = [4, 1, 5, 0, 3, 2]
    d = dec(True)
    np.testing.assert_allclose(
        d(x, Tensor(mem[:, perm])).data, d(x, Tensor(mem)).data, atol=1e-9
    )


def test_blocks_rope_decoder_future_words_do_not_change_the_past():
    d = dec(True)
    x = data(1, 1, 5, 8)
    x2 = x.copy()
    x2[:, 3:] = data(9, 1, 2, 8)
    mem = Tensor(data(2, 1, 6, 8))
    a = d(Tensor(x), mem).data
    b = d(Tensor(x2), mem).data
    np.testing.assert_allclose(a[:, :3], b[:, :3], atol=1e-9)
