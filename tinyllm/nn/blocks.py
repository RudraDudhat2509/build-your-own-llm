"""Blocks: the repeating unit of a transformer, made of the layers you already built."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.feedforward import FeedForward
from tinyllm.nn.layernorm import LayerNorm
from tinyllm.nn.mask import causal_mask
from tinyllm.nn.multihead import MultiHeadAttention


class EncoderBlock:
    """One block of an encoder.

    Uses, from your other files (already imported above):
      LayerNorm(dim)                      layer(x) -> each word rescaled to a steady size
          layer.parameters() -> [gamma, beta]
      MultiHeadAttention(dim, n_heads, rng, rope=False)
          rope=True turns q and k in self-attention only; ignored when context is given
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
        rope : bool=False
    ) -> None:
        """Make the block's parts: self.ln1, self.attn, self.ln2, self.ffn.

        dim is the size of each word, n_heads the number of attention heads
        (ValueError if dim is not a multiple of it), hidden the feed-forward
        width (4 * dim if None), rng the source of the starting weights.
        """
        if rng is None:
            rng=np.random.default_rng()
        self.ln1=LayerNorm(dim)
        self.ln2=LayerNorm(dim)
        self.attn=MultiHeadAttention(dim,n_heads,rng,rope)
        self.ffn=FeedForward(dim,hidden,rng)
        

    def __call__(self, x: Tensor, mask: np.ndarray | None = None) -> Tensor:
        """Return the block's output for x.

        x has shape (batch, words, dim) and the result has the same shape.
        mask is an optional True/False array of shape (words, words),
        True = may look.
        """
        x=x+self.attn(self.ln1(x),mask=mask)
        x=x+self.ffn(self.ln2(x))
        return x

    def parameters(self) -> list[Tensor]:
        """Return every Tensor training changes, in the order ln1, attn, ln2, ffn."""
        return self.ln1.parameters()+self.attn.parameters()+self.ln2.parameters()+self.ffn.parameters()


class DecoderBlock:
    """One block of a decoder.

    Uses, from your other files (already imported above):
      LayerNorm(dim), MultiHeadAttention(dim, n_heads, rng), FeedForward(dim, hidden, rng)
          as in EncoderBlock; each has layer.parameters() -> list of tensors
      MultiHeadAttention layer(x, context=None, mask=None)
          x asks the questions; keys and values come from context when it is given
      causal_mask(n) -> (n, n) True/False array, True where column <= row
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden: int | None = None,
        rng: np.random.Generator | None = None,
        rope: bool =False
    ) -> None:
        """Make the block's parts: ln1, self_attn, ln2, cross_attn, ln3, ffn.

        Arguments are as in EncoderBlock. Every part is its own object with
        its own weights.
        """
        if rng is None:
            rng=np.random.default_rng()
        self.ln1=LayerNorm(dim)
        self.ln2=LayerNorm(dim)
        self.ln3=LayerNorm(dim)
        self.self_attn=MultiHeadAttention(dim,n_heads,rng,rope)
        self.cross_attn=MultiHeadAttention(dim,n_heads,rng)
        self.ffn=FeedForward(dim,hidden,rng)
        
    def __call__(
        self,
        x: Tensor,
        memory: Tensor,
        memory_mask: np.ndarray | None = None,
    ) -> Tensor:
        """Return the block's output for x, the sentence being written.

        x has shape (batch, words, dim). memory is the encoder's output for
        the input sentence, shape (batch, memory_words, dim), where
        memory_words may differ from words. memory_mask is None or a bool
        array that broadcasts to (batch, heads, words, memory_words), True
        where a memory word may be looked at (key_mask gives one of shape
        (batch, 1, 1, memory_words)). None means every memory word may be
        looked at. The result has the same shape as x.

        Raise ValueError if some word may look at no memory word at all.
        """
        
        x=x+self.self_attn(self.ln1(x),mask=causal_mask(x.shape[1]))
        x=x+self.cross_attn(self.ln2(x),context=memory,mask=memory_mask)
        x=x+self.ffn(self.ln3(x))
        return x

    def parameters(self) -> list[Tensor]:
        """Return every Tensor training changes: ln1, self_attn, ln2, cross_attn, ln3, ffn."""
        return self.ln1.parameters()+self.self_attn.parameters()+self.ln2.parameters()+self.cross_attn.parameters()+self.ln3.parameters()+self.ffn.parameters()
