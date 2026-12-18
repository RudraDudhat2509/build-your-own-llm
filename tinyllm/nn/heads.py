"""Cut each word's numbers into slices, one slice per attention head, and glue them back."""

from __future__ import annotations

from tinyllm.engine.tensor import Tensor


def split_heads(x: Tensor, n_heads: int) -> Tensor:
    """Turn (batch, words, dim) into (batch, n_heads, words, dim // n_heads).

    Head h gets numbers h * head_dim up to (h + 1) * head_dim of every word,
    where head_dim = dim // n_heads. Words stay in order inside each head.
    Raise ValueError if dim is not a multiple of n_heads. Build it from
    Tensor operations so blame flows back to x.
    """
    b,w,dim=x.shape
    if dim%n_heads!=0:
        raise ValueError("not a multiple")
    head_dim=dim//n_heads
    reshaped=x.reshape(b,w,n_heads,head_dim)
    axes=list(range(len(reshaped.shape)))
    axes[1],axes[2]=axes[2],axes[1]
    return reshaped.transpose(*axes)


def merge_heads(x: Tensor) -> Tensor:
    """Turn (batch, n_heads, words, head_dim) back into (batch, words, n_heads * head_dim).

    The exact reverse of split_heads: merge_heads(split_heads(x, h)) is x.
    """
    b,nh,w,h=x.shape
    axes=list(range(len(x.shape)))
    axes[1],axes[2]=axes[2],axes[1]
    x=x.transpose(*axes)
    return x.reshape(b,w,nh*h)