"""Lists of different lengths to one rectangle, and which cells are real."""

from __future__ import annotations

import numpy as np


def pad_batch(seqs: list[list[int]], pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Stack id lists of different lengths into one rectangle.

    seqs is a list of lists of non-negative ints. Returns (ids, keep): ids is an
    int64 array of shape (len(seqs), longest), each list sitting at the left of
    its row with the rest of the row filled with pad_id; keep is a bool array of
    the same shape, True where the cell holds a real id. Both are new arrays.
    The lists passed in are left unchanged.

    Raise ValueError if seqs is empty, if any list in it is empty, if pad_id is
    negative, or if pad_id appears inside any list.
    """
    if pad_id<0:
        raise ValueError("Negative pad_id")
    if not seqs:
        raise ValueError("seqs is empty")
    r=len(seqs)
    c=0
    for seq in seqs:
        if pad_id in seq or not seq:
            raise ValueError("Pad id in seq or seq is empty")
        if c<len(seq):
            c=len(seq)
    
    ids=np.full((r,c),pad_id,dtype=np.int64)
    keep=np.full((r,c),False)

    for i,seq in enumerate(seqs):
        ids[i,:len(seq)]=seq
        keep[i,:len(seq)]=True
    return (ids,keep)

