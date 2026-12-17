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
    softmaxed=logits.softmax()
    target=np.eye(logits.shape[1])[targets]
    prob=(softmaxed*target).sum(axis=1)
    prob=-prob.log()
    return prob.mean()
