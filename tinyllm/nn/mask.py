"""The causal mask: a grid saying which words each word is allowed to look at."""

from __future__ import annotations

import numpy as np


def causal_mask(n: int) -> np.ndarray:
    """Return an (n, n) True/False grid. Row i, column j is True when j <= i.

    Row i is the word asking and column j is the word being looked at, so a
    word may look at itself and the words before it, never at later words.
    The dtype must be bool. Raise ValueError if n is less than 1.
    """
    if n <1:
        raise ValueError("n must be greater than 1 or equal")
    return np.array([[j<=i for j in range(n)] for i in range(n)],dtype=bool)
