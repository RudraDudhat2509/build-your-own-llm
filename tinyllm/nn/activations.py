"""Activation functions: a bend between two Linear layers."""

from __future__ import annotations

import numpy as np

from tinyllm.engine.tensor import Tensor


def gelu(x: Tensor) -> Tensor:
    """Return 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x ** 3))), number by number.

    x can have any shape and the result has the same shape. Negative numbers
    are squashed close to 0, large positive numbers pass through almost
    unchanged, and 0 stays 0. Build it from Tensor operations so blame flows
    back to x. Use math.pi (or numpy's pi) for pi.
    """
    return 0.5* x * (1+ Tensor.tanh(Tensor((2/np.pi)**0.5) *(x + 0.044715 *x**3)))
