"""The decoder: the sentence being written, plus the encoder's reading of the input."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.blocks import DecoderBlock
from tinyllm.nn.embedding import Embedding
from tinyllm.nn.layernorm import LayerNorm


class Decoder:
    """Writes one vector per word, looking back at the encoder's output.

    Uses, from your other files (already imported above):
      Embedding(vocab_size, dim, rng)
          layer(ids) -> Tensor (..., dim); ids is an integer array; ValueError on a bad id
          layer.parameters() -> [weight]
      DecoderBlock(dim, n_heads, hidden, rng, rope)
          layer(x, memory) -> Tensor, same shape as x
          layer.parameters() -> 26 tensors
      LayerNorm(dim)
          layer(x) -> Tensor, same shape as x
          layer.parameters() -> [gamma, beta]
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
        """Make the parts: self.embed, self.blocks (a list of n_layers), self.norm.

        Raise ValueError if n_layers is below 1. Every block must start with
        different weights. rope defaults to True and is passed to every block.
        """
        if n_layers<1:
            raise ValueError("No of layers must be >=1")
        if rng is None:
            rng=np.random.default_rng()
        self.embed=Embedding(vocab_size,dim,rng)
        self.blocks=[DecoderBlock(dim,n_heads,hidden,rng,rope) for _ in range(n_layers)]
        self.norm=LayerNorm(dim)

    def __call__(
        self,
        ids: np.ndarray,
        memory: Tensor,
        memory_mask: np.ndarray | None = None,
    ) -> Tensor:
        """Return one vector per word: shape (batch, words, dim).

        ids is an integer array of shape (batch, words). memory is the
        encoder's output, shape (batch, memory_words, dim), where
        memory_words may differ from words. Every block receives memory.
        memory_mask is None or a bool array that broadcasts to
        (batch, heads, words, memory_words), True where a memory word may be
        looked at (key_mask gives one of shape (batch, 1, 1, memory_words)).
        None means every memory word may be looked at. Every block receives it.

        Raise ValueError if some word may look at no memory word at all.
        """
        embeddings=self.embed(ids)
        res=embeddings
        for block in self.blocks:
            ans=block(res,memory,memory_mask=memory_mask)
            res=ans
        return self.norm(res)



    def parameters(self) -> list[Tensor]:
        """Return every Tensor training changes: embed, then each block in order, then norm."""
        block_params=[]
        for b in self.blocks:
            block_params.extend(b.parameters())
        return self.embed.parameters()+block_params+self.norm.parameters()

