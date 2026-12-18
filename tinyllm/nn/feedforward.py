"""The feed-forward layer: after words have talked, each word thinks on its own."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.activations import gelu
from tinyllm.nn.linear import Linear


class FeedForward:
    """Linear to a wider size, a gelu bend, then Linear back to the original size.

    Uses, from your other files (already imported above):
      Linear(in_features, out_features, rng)   layer(x) -> x @ weight + bias
          layer.parameters() -> [weight, bias]
      gelu(x: Tensor) -> Tensor                the bend, number by number
    """

    def __init__(
        self, dim: int, hidden: int | None = None, rng: np.random.Generator | None = None
    ) -> None:
        """Make self.w1 = Linear(dim, hidden) and self.w2 = Linear(hidden, dim).

        hidden is the wider size in the middle. If it is None, use 4 * dim.
        Make one rng if none is given and pass that same rng to both Linears,
        so they start with different weights.
        """
        if hidden is None: 
            hidden=4*dim
        if rng is None:
            rng=np.random.default_rng()
        self.w1=Linear(dim,hidden,rng)
        self.w2=Linear(hidden,dim,rng)

    def __call__(self, x: Tensor) -> Tensor:
        """Return w2(gelu(w1(x))).

        x has shape (..., dim) with at least two axes, and the result has the
        same shape. Every word is handled on its own, with the same weights.
        """
        return self.w2(gelu(self.w1(x)))

    def parameters(self) -> list[Tensor]:
        """Return every Tensor training changes: w1's weight and bias, then w2's."""
        return self.w1.parameters()+self.w2.parameters()
