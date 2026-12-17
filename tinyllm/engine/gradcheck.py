"""Check the engine's gradients against slopes measured by nudging."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tinyllm.engine.tensor import Tensor


def numerical_grad(
    fn: Callable[..., Tensor], inputs: list[Tensor], t: Tensor, eps: float = 1e-6
) -> np.ndarray:
    """Measure the gradient of fn(*inputs) with respect to t, without backward.

    Each number in t.data is nudged up and down by eps, one at a time, and the
    change in the output gives its slope. t is one of the tensors in inputs,
    fn returns a Tensor holding one number, and t.data is left as it was found.
    Returns an array the same shape as t.
    """
    grad = np.zeros_like(t.data)
    for i in np.ndindex(t.shape):
        old = t.data[i]
        t.data[i] = old + eps
        up = fn(*inputs).data
        t.data[i] = old - eps
        down = fn(*inputs).data
        t.data[i] = old
        grad[i] = (up - down) / (2 * eps)
    return grad


def gradcheck(fn: Callable[..., Tensor], inputs: list[Tensor], eps: float = 1e-6) -> float:
    """Compare backward() with measured slopes, for every number in every input.

    fn takes the inputs and returns a Tensor holding one number. Returns the
    largest error found: relative for large gradients, absolute for ones below
    1. A correct backward gives something tiny, well under 1e-5. The inputs
    are left holding the gradients from backward().
    """
    for t in inputs:
        t.zero_grad()
    fn(*inputs).backward()

    worst = 0.0
    for t in inputs:
        measured = numerical_grad(fn, inputs, t, eps)
        scale = np.maximum(1.0, np.maximum(np.abs(t.grad), np.abs(measured)))
        error = np.abs(t.grad - measured) / scale
        worst = max(worst, float(error.max(initial=0.0)))
    return worst
