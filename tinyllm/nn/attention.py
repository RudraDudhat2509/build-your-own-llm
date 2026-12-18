"""Attention: every word looks at the other words and blends in what it finds."""

from __future__ import annotations
import numpy as np
from tinyllm.engine.tensor import Tensor


def attention(q: Tensor, k: Tensor, v: Tensor,mask: np.ndarray | None = None) -> tuple[Tensor, Tensor]:
    """Return (out, weights) for queries q, keys k and values v.

    q has shape (..., n_q, d), k has shape (..., n_k, d) and v has shape
    (..., n_k, d_v), where ... is any number of leading axes that match.

    scores  = q @ (k with its last two axes swapped) / sqrt(d)   (..., n_q, n_k)
    weights = softmax of scores along the last axis              (..., n_q, n_k)
    out     = weights @ v                                        (..., n_q, d_v)

    Raise ValueError if q and k do not have the same d, or if k and v do not
    have the same number of words. Build it from Tensor operations so blame
    flows back to q, k and v.
    """

    d=q.shape[-1]
    dk,nk=k.shape[-1],k.shape[-2]
    nkv=v.shape[-2]
    if mask is not None:
        if not mask.any(axis=-1).all():
            raise ValueError("At least one row in mask is entirely False")    
    if d!=dk:
        raise ValueError("shape mismatch between both ds in q and k")
    if nkv!=nk:
        raise ValueError("shape mismatch no of words")
    n=len(k.shape)
    axes=list(range(n))
    axes[-1],axes[-2]=axes[-2],axes[-1]
    kt=k.transpose(*axes)
    scores=(q@kt)/(d**0.5)
    if mask is not None:
        scores=scores+np.where(mask,0.0,-1e9)
    weights=scores.softmax(axis=-1)
    return (weights @ v,weights)
