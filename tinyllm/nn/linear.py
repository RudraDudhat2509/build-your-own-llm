"""A layer that turns each input vector into a new vector of a chosen size."""
from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor


class Linear:
    """out = x @ weight + bias, applied to every row of x on its own."""

    def __init__(
        self, in_features: int, out_features: int, rng: np.random.Generator | None = None
    ) -> None:
        """Make weight, shape (in_features, out_features), and bias, shape (out_features,).

        Both are Tensors. weight is random normal with standard deviation
        1/sqrt(in_features), drawn from rng so that a seed repeats it (a fresh
        default_rng() if none is given). bias starts at zero.
        """
        if rng is None:
            rng=np.random.default_rng()
        self.weight=Tensor(rng.normal(size=(in_features,out_features),scale=1/np.sqrt(in_features)))
        self.bias=Tensor([0]*out_features)

    def __call__(self, x: Tensor) -> Tensor:
        """Return x @ weight + bias.

        x has shape (..., in_features) with at least two dimensions, and the
        result has shape (..., out_features).
        """
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        """Return the tensors that training changes: weight, then bias."""
        return [self.weight,self.bias]
