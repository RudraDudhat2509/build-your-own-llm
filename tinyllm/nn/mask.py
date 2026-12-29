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


def key_mask(keep: np.ndarray) -> np.ndarray:
    """Turn a real-or-padding grid into a mask attention can use.

    keep is a bool array of shape (batch, words), True where a word is real
    (the second array pad_batch returns). Returns a new bool array of shape
    (batch, 1, 1, words) with the same True and False values, which attention
    accepts as its mask and which applies to every head and every asking word.
    Changing the result never changes keep.

    Raise ValueError if keep is not a 2-D bool array, or if any row has no True.
    """
    if keep.ndim!=2 or keep.dtype!=bool:
        raise ValueError("Keep expected 2-D bool")
    for row in keep:
        if not (row==True).any():
            raise ValueError("there exists a row with no True")
    batch,words=keep.shape
    new_keep=np.array(keep.reshape(batch,1,1,words))
    return new_keep



