"""The full attention layer: projections, several heads, and a final projection."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.attention import attention
from tinyllm.nn.heads import merge_heads, split_heads
from tinyllm.nn.linear import Linear
from tinyllm.nn.rope import apply_rope, rope_angles


class MultiHeadAttention:
    """Attention with n_heads heads. Words ask, other words answer, heads run side by side.

    Uses, from your other files (already imported above, for the RoPE step):
      rope_angles(n_words, head_dim) -> (cos, sin), each (n_words, head_dim // 2)
      apply_rope(x, cos, sin) -> Tensor, same shape as x
          x has shape (..., words, head_dim); head_dim must be even
    """

    def __init__(
        self, dim: int, n_heads: int, rng: np.random.Generator | None = None,rope: bool= False
    ) -> None:
        """Make four Linear(dim, dim) layers: self.wq, self.wk, self.wv, self.wo.

        wq, wk and wv make the queries, keys and values. wo mixes the glued
        heads at the end. Keep self.n_heads. Raise ValueError if dim is not a
        multiple of n_heads. All four layers must start with different
        weights, so make one rng if none is given and pass that same rng to
        every Linear (each draw from it gives new numbers).
        """
        if dim%n_heads!=0:
            raise ValueError("Dim not multiple of no of heads")
        if rng is None:
            rng=np.random.default_rng()
        self.wq=Linear(dim,dim,rng)
        self.wk=Linear(dim,dim,rng)
        self.wv=Linear(dim,dim,rng)
        self.wo=Linear(dim,dim,rng)
        self.n_heads=n_heads
        self.rope=rope
        if (dim//n_heads)%2!=0 and rope:
            raise ValueError("head dim is odd expected even")
        

    def __call__(
        self,
        x: Tensor,
        context: Tensor | None = None,
        mask: np.ndarray | None = None,
    ) -> Tensor:
        """Return the attention output, same shape as x: (batch, words, dim).

        x supplies the queries. The keys and values come from context, or from
        x itself when context is None (self-attention). context has shape
        (batch, context_words, dim), and its word count may differ from x's.
        mask is passed straight to attention (True = may look), with shape
        (words, context_words).

        Steps: project, split into heads, attention, merge heads, wo.
        """
        q=self.wq(x) 
        if context is None:
            k=self.wk(x)
            v=self.wv(x)
        else:
            k=self.wk(context)
            v=self.wv(context)
        q,k,v=split_heads(q,self.n_heads),split_heads(k,self.n_heads),split_heads(v,self.n_heads)
        if self.rope and context is None:
            nw,hd=q.shape[-2:]
            cos,sin=rope_angles(nw,hd)
            q,k=apply_rope(q,cos,sin),apply_rope(k,cos,sin)
        out,_=attention(q,k,v,mask)
        merged= merge_heads(out)
        return self.wo(merged)
        

    def parameters(self) -> list[Tensor]:
        """Return every Tensor training changes: wq, wk, wv, wo, each weight then bias."""
        return self.wq.parameters()+self.wk.parameters()+self.wv.parameters()+self.wo.parameters()
