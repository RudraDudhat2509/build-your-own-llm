"""Blocks: the repeating unit of a transformer, made of the layers you already built."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.feedforward import FeedForward
from tinyllm.nn.layernorm import LayerNorm
from tinyllm.nn.multihead import MultiHeadAttention


class EncoderBlock:
    """Words talk (attention), then each word thinks (feed-forward), each with a shortcut.

    Uses, from your other files (already imported above):
      LayerNorm(dim)                      layer(x) -> each word rescaled to a steady size
          layer.parameters() -> [gamma, beta]
      MultiHeadAttention(dim, n_heads, rng)
          layer(x, context=None, mask=None) -> Tensor, same shape as x
          layer.parameters() -> 8 tensors
      FeedForward(dim, hidden, rng)       layer(x) -> Tensor, same shape as x
          layer.parameters() -> 4 tensors
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Make self.ln1, self.attn, self.ln2 and self.ffn.

        ln1 and ln2 are LayerNorm(dim). attn is MultiHeadAttention(dim,
        n_heads, rng). ffn is FeedForward(dim, hidden, rng). Make one rng if
        none is given and pass that same rng to attn and ffn.
        """
        if rng is None:
            rng=np.random.default_rng()
        self.ln1=LayerNorm(dim)
        self.ln2=LayerNorm(dim)
        self.attn=MultiHeadAttention(dim,n_heads,rng)
        self.ffn=FeedForward(dim,hidden,rng)

    def __call__(self, x: Tensor, mask: np.ndarray | None = None) -> Tensor:
        """Run the two steps, each with a shortcut that adds the input back.

            x = x + attn(ln1(x), mask=mask)
            x = x + ffn(ln2(x))

        x has shape (batch, words, dim) and the result has the same shape.
        mask goes to attn unchanged (True = may look), shape (words, words).
        The LayerNorm comes first inside each step, before the layer.
        """
        x=x+self.attn(self.ln1(x),mask=mask)
        x=x+self.ffn(self.ln2(x))
        return x

    def parameters(self) -> list[Tensor]:
        """Return every Tensor training changes, in the order ln1, attn, ln2, ffn."""
        return self.ln1.parameters()+self.attn.parameters()+self.ln2.parameters()+self.ffn.parameters()
