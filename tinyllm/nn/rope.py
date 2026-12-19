"""Rotary position information: the model learns where each word sits."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor, concat


def rope_angles(
    n_words: int, head_dim: int, base: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (cos, sin), the rotation tables for words 0 to n_words - 1.

    Each is a float array of shape (n_words, head_dim // 2): row p holds the
    cos (or sin) of the angles that word p's number pairs are turned by.
    Raise ValueError if head_dim is odd or if n_words is less than 1.
    """
    if n_words<1:
        raise ValueError("no of words must be >=1")
    if head_dim%2==1:
        raise ValueError("head_dim expected even, got odd")
    speed=[]
    cos=[]
    sin=[]
    for p in range(n_words):
        crow=[]
        srow=[]
        for i in range(head_dim//2):
            speed.append(base**(-2*i/head_dim))
            angle=p*speed[i]
            crow.append(np.cos(angle))
            srow.append(np.sin(angle))
        cos.append(crow)
        sin.append(srow)
    return (np.array(cos),np.array(sin))  


def apply_rope(x: Tensor, cos: np.ndarray, sin: np.ndarray) -> Tensor:
    """Turn every word's numbers by the angles in the cos and sin tables.

    Uses, from your other files and from the Tensor you built:
      rope_angles(n_words, head_dim) -> (cos, sin), each (n_words, head_dim // 2)
      Tensor slicing, x[..., a:b], gives the numbers a up to b of the last axis
      concat([t1, t2], axis=-1) glues Tensors together along an axis
      Tensor * numpy array, Tensor + and - all work (cos and sin can be used
      as they are)

    x has shape (..., words, head_dim). cos and sin have shape
    (words, head_dim // 2), one row per word. Number i of a word is paired with
    number i + head_dim // 2, so the first half of a word's numbers is paired
    with the second half. The result has the same shape as x. Raise ValueError
    if head_dim is odd, or if cos and sin do not match x in the number of words
    and in head_dim // 2.
    """
    head_dim=x.shape[-1]
    if head_dim%2==1:
        raise ValueError("head_dim expected even, got odd")
    n_wordsc,n_wordss,n_words=cos.shape[0],sin.shape[0],x.shape[-2]
    if n_wordsc!=n_wordss or n_wordss!=n_words or n_wordsc!=n_words:
        raise ValueError("No of words dont match")
    if cos.shape[-1]!=head_dim//2 or sin.shape[-1]!=head_dim//2:
        raise ValueError("shape mismatch between sin and cos")
    first=x[...,:head_dim//2]
    second=x[...,head_dim//2:]
    newf=first*cos-second*sin
    news=first*sin+second*cos
    return concat([newf,news],axis=-1)

