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
