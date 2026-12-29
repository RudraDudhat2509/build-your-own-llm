"""How wrong the model was, as one number."""
from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Average of -log(probability the model gave to the right answer).

    logits: raw scores, shape (batch, classes)
    targets: index of the right class for each row, shape (batch,)
    Returns a Tensor holding one number.
    """
    s=logits-logits.data.max(axis=1,keepdims=True)
    log_probs=s-s.exp().sum(axis=1,keepdims=True).log()
    target=np.eye(logits.shape[1])[targets]
    log_prob=(log_probs*target).sum(axis=1)
    return (-log_prob).mean()


def masked_cross_entropy(logits: Tensor, targets: np.ndarray, keep: np.ndarray) -> Tensor:
    """cross_entropy over whole sentences, counting only the real words.

    Uses, from this file: cross_entropy(logits, targets) -> Tensor with one
    number; logits (n, classes), targets (n,) integer ids.

    logits: raw scores, shape (batch, words, vocab)
    targets: index of the right word for every cell, integer array (batch, words)
    keep: bool array (batch, words), True where the cell is a real word and
        False where it is padding (the second array pad_batch returns)
    Returns a Tensor holding one number: the average loss over the cells where
    keep is True. Cells where keep is False add nothing to the number and
    receive no gradient.

    Raise ValueError if logits is not 3-D, if targets or keep does not have
    shape (batch, words), if keep is not a bool array, if keep has no True at
    all, or if any target is below 0 or not below vocab.
    """
    if len(logits.shape)!=3:
        raise ValueError("Logits expected 3-d")
    b,w=logits.shape[:-1]
    if targets.shape!=(b,w) or keep.shape!=(b,w):
        raise ValueError("Shape mismatch")
    if keep.dtype != bool:
        raise ValueError("keep expected bool")
    if not keep.any():
        raise ValueError("keep has no real cell")
    vocab=logits.shape[-1]
    if (targets<0).any() or (targets>=vocab).any():
        raise ValueError("target outside 0..vocab-1")
    s=logits-logits.data.max(axis=-1,keepdims=True)
    log_probs=s-s.exp().sum(axis=-1,keepdims=True).log()
    weights=keep/keep.sum()
    picked=np.eye(vocab)[targets]*weights[...,None]
    return -(log_probs*picked).sum()
