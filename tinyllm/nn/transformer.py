"""The whole model: read the input sentence, write the output sentence, one score per word choice."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.decoder import Decoder
from tinyllm.nn.encoder import Encoder
from tinyllm.nn.linear import Linear
from tinyllm.nn.mask import key_mask


class Transformer:
    """Encoder, decoder, and an output layer that scores every word in the vocabulary.

    Uses, from your other files (already imported above):
      Encoder(vocab_size, dim, n_heads, n_layers, hidden, rng, rope)
          layer(ids, mask=None) -> Tensor (batch, words, dim)
          layer.parameters() -> list of tensors
      Decoder(vocab_size, dim, n_heads, n_layers, hidden, rng, rope)
          layer(ids, memory) -> Tensor (batch, words, dim); memory is an encoder output
          layer.parameters() -> list of tensors
      Linear(in_dim, out_dim, rng)
          layer(x) -> Tensor, last axis becomes out_dim
          layer.parameters() -> [weight, bias]
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        n_heads: int,
        n_layers: int,
        hidden: int | None = None,
        rng: np.random.Generator | None = None,
        rope: bool = True,
    ) -> None:
        """Make the parts: self.encoder, self.decoder, self.out.

        One vocabulary and one n_layers for both halves. Raise ValueError if
        n_layers is below 1. Encoder, decoder and the output layer must all
        start with different weights. rope defaults to True and reaches both
        halves.
        """
        if n_layers<1:
            raise ValueError("No of layers must be >=1")
        if rng is None:
            rng=np.random.default_rng()
        self.encoder=Encoder(vocab_size,dim,n_heads,n_layers,hidden,rng,rope)
        self.decoder=Decoder(vocab_size, dim, n_heads, n_layers, hidden, rng, rope)
        self.out=Linear(dim,vocab_size,rng)

    def __call__(
        self,
        src_ids: np.ndarray,
        tgt_ids: np.ndarray,
        src_keep: np.ndarray | None = None,
    ) -> Tensor:
        """Return scores for the next word at every output position.

        src_ids is the input sentence, integer array (batch, src_words).
        tgt_ids is the output sentence written so far, integer array
        (batch, tgt_words); src_words and tgt_words may differ. src_keep is
        None or a bool array (batch, src_words), True where a source word is
        real and False where it is padding (the second array pad_batch
        returns); None means every source word is real. Padding is hidden from
        the encoder and from the decoder's look at the source. The result has
        shape (batch, tgt_words, vocab_size): raw scores, not probabilities.

        Raise ValueError if src_keep is not a 2-D bool array, or if any row
        has no True.
        """
        mask=None if src_keep is None else key_mask(src_keep)
        encode_out=self.encoder(src_ids,mask=mask)
        decoder_out=self.decoder(tgt_ids,encode_out,memory_mask=mask)
        return self.out(decoder_out)

    def parameters(self) -> list[Tensor]:
        """Return every Tensor training changes: encoder, then decoder, then out."""
        return self.encoder.parameters()+self.decoder.parameters()+self.out.parameters()
