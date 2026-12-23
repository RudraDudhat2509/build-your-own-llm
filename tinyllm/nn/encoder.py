"""The encoder: word numbers in, one rich vector per word out."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.blocks import EncoderBlock
from tinyllm.nn.embedding import Embedding
from tinyllm.nn.layernorm import LayerNorm


class Encoder:
    """Reads a whole sentence at once and returns one vector per word.

    Uses, from your other files (already imported above):
      Embedding(vocab_size, dim, rng)
          layer(ids) -> Tensor (..., dim); ids is an integer array; ValueError on a bad id
          layer.parameters() -> [weight]
      EncoderBlock(dim, n_heads, hidden, rng, rope)
          layer(x, mask=None) -> Tensor, same shape as x
          layer.parameters() -> 16 tensors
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
            raise ValueError("no of layer must be >=1")
        if rng is None:
            rng=np.random.default_rng()
        self.embed=Embedding(vocab_size,dim,rng)
        self.blocks=[EncoderBlock(dim,n_heads,hidden,rng,rope) for _ in range(n_layers)]
        self.norm=LayerNorm(dim)

    def __call__(self, ids: np.ndarray, mask: np.ndarray | None = None) -> Tensor:
        """Return one vector per word: shape (batch, words, dim).

        ids is an integer array of shape (batch, words). mask is an optional
        True/False array of shape (words, words), True = may look, and every
        block receives it.
        """
        embeddings=self.embed(ids)
        res=embeddings
        for block in self.blocks:
           
            ans=block(res,mask=mask)
            res=ans
        return self.norm(res)
        
        
    def parameters(self) -> list[Tensor]:
        """Return every Tensor training changes: embed, then each block in order, then norm."""
        block_params=[]
        for block in self.blocks:
            block_params.extend(block.parameters())
        return self.embed.parameters()+block_params+self.norm.parameters()
