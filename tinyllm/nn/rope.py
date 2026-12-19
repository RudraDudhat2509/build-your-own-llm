"""Rotary position information: the model learns where each word sits."""

from __future__ import annotations

import numpy as np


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
