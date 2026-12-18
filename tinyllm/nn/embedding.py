"""A table that turns each word number into its own vector."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor


class Embedding:
    """One row per word in the vocabulary. Looking up a word number gives its row."""

    def __init__(
        self, vocab_size: int, dim: int, rng: np.random.Generator | None = None
    ) -> None:
        """Make weight, shape (vocab_size, dim), a Tensor of small random numbers.

        weight is random normal with standard deviation 0.02, drawn from rng so
        that a seed repeats it (a fresh default_rng() if none is given). Keep
        vocab_size, because __call__ needs it to check the ids.
        """
        if rng is None:
            rng=np.random.default_rng()
        self.weight=Tensor(rng.normal(size=(vocab_size,dim),scale=0.02))
        self.vocab_size=vocab_size

    def __call__(self, ids: np.ndarray) -> Tensor:
        """Return the row of weight for every id in ids.

        ids is an integer array of any shape, and the result has shape
        ids.shape + (dim,). Raise ValueError if any id is below 0 or at or
        above vocab_size. (numpy would quietly count -1 from the end.)
        """
        if (ids>=self.vocab_size).any() or (ids<0).any():
            raise ValueError("Id not in vocab")   
        return self.weight[ids]
    
    def parameters(self) -> list[Tensor]:
        """Return the tensors that training changes: just weight, in a list."""
        return [self.weight]
