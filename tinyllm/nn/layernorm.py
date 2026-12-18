"""A layer that rescales each word's numbers to a steady size."""

from __future__ import annotations

from tinyllm.engine.tensor import Tensor


class LayerNorm:
    """Shift each vector to average 0, squeeze it to spread 1, then rescale it.

    Every vector (every word) is handled on its own, along the last axis.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        """Make gamma, shape (dim,), all ones, and beta, shape (dim,), all zeros.

        Both are Tensors. Keep eps, a tiny number that __call__ adds before the
        square root so a vector with no spread cannot divide by zero.
        """
        self.gamma=Tensor([1]*dim)
        self.beta=Tensor([0]*dim)
        self.eps=eps
    def __call__(self, x: Tensor) -> Tensor:
        """Return gamma * (x - mean) / sqrt(variance + eps) + beta.

        mean and variance are taken over the last axis only, one pair per
        vector. x has shape (..., dim) and the result has the same shape.
        Build it from Tensor operations so blame can flow back to x, gamma
        and beta.
        """
        mean=x.mean(axis=-1,keepdims=True)
        var=((x-mean)**2).mean(axis=-1,keepdims=True)
        return self.gamma*((x-mean)/(var+self.eps)**0.5)+self.beta

    def parameters(self) -> list[Tensor]:
        """Return the tensors that training changes: gamma, then beta."""
        return [self.gamma,self.beta]
