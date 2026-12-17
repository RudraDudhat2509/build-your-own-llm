"""Arrays that remember how they were made, so gradients can flow back."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from tinyllm.engine.broadcast import unbroadcast


class Tensor:
    """An array that remembers what made it, so gradients can flow back."""

    __array_priority__ = 100  # makes `ndarray + Tensor` call our __radd__

    def __init__(self, data: ArrayLike, parents: tuple[Tensor, ...] = ()) -> None:
        """Hold data as a float array, with a zero grad of the same shape.

        parents are the tensors this one was made from. A starting tensor has
        none, and its _backward does nothing.
        """
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.parents = parents
        self._backward = lambda: None

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the data."""
        return self.data.shape

    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        """Return self + other. other may be a Tensor, number or array."""
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data + other.data, parents=(self, other))

        def backward() -> None:
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)

        out._backward = backward
        return out

    def __radd__(self, other: ArrayLike) -> Tensor:
        """Return other + self."""
        return self + other

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        """Return self * other, element by element."""
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def backward() -> None:
            self.grad += unbroadcast(other.data * out.grad, self.shape)
            other.grad += unbroadcast(self.data * out.grad, other.shape)

        out._backward = backward
        return out

    def __rmul__(self, other: ArrayLike) -> Tensor:
        """Return other * self."""
        return self * other

    def __neg__(self) -> Tensor:
        """Return -self, built from multiply."""
        return self * (-1)

    def __sub__(self, other: Tensor | ArrayLike) -> Tensor:
        """Return self - other, built from add and multiply."""
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return self + (-1) * other

    def __rsub__(self, other: ArrayLike) -> Tensor:
        """Return other - self."""
        return -1 * self + other

    def __pow__(self, k: float) -> Tensor:
        """Return self ** k. k is a plain number, not a Tensor."""
        out = Tensor(self.data**k, (self,))

        def backward() -> None:
            self.grad += unbroadcast(out.grad * k * (self.data ** (k - 1)), self.shape)

        out._backward = backward
        return out

    def __truediv__(self, other: Tensor | ArrayLike) -> Tensor:
        """Return self / other, built from multiply and power."""
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return self * (other ** (-1))

    def __rtruediv__(self, other: ArrayLike) -> Tensor:
        """Return other / self."""
        return (self ** (-1)) * other

    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        """Return self @ other, for matrices or stacks of matrices.

        Each parent's gradient is the arrived gradient times the other parent,
        transposed on its last two axes, then summed over any reused batch dims.

        Raises:
            ValueError: either side has fewer than 2 dimensions.
        """
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if self.data.ndim < 2 or other.data.ndim < 2:
            raise ValueError("flat list")

        out = Tensor(self.data @ other.data, (self, other))

        def backward() -> None:
            self.grad += unbroadcast(
                out.grad @ np.swapaxes(other.data, -1, -2), self.shape
            )
            other.grad += unbroadcast(
                np.swapaxes(self.data, -1, -2) @ out.grad, other.shape
            )

        out._backward = backward
        return out

    def sum(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        """Sum over the given axis, or over everything if axis is None.

        Every number that went into a total gets that total's full gradient, so
        a removed axis is put back before the gradient is broadcast to self.
        """
        out = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), parents=(self,))

        def backward() -> None:
            expanded_out = out.grad
            if axis is not None and not keepdims:
                expanded_out = np.expand_dims(np.array(out.grad), axis)
            self.grad += expanded_out

        out._backward = backward
        return out

    def mean(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        """Average over the given axis, or over everything if axis is None.

        Built from sum and divide, so it needs no backward of its own.
        """
        total = self.sum(axis=axis, keepdims=keepdims)
        out = total / (self.data.size / total.data.size)
        return out

    def reshape(self, *shape: int) -> Tensor:
        """Return the same numbers arranged in a new shape.

        The gradient takes the same trip backwards, reshaped to the old shape.
        """
        out = Tensor(np.reshape(self.data, shape), parents=(self,))

        def backward() -> None:
            self.grad += np.reshape(out.grad, self.shape)

        out._backward = backward
        return out

    def transpose(self, *axes: int) -> Tensor:
        """Reorder the axes. With no axes given, reverse them all.

        The gradient is transposed by the inverse permutation, argsort(axes).
        """
        out = Tensor(self.data.transpose(*axes), parents=(self,))

        def backward() -> None:
            if axes:
                self.grad += out.grad.transpose(np.argsort(axes))
            else:
                self.grad += out.grad.T

        out._backward = backward
        return out

    def exp(self) -> Tensor:
        """Return e ** self, element by element.

        e**x is its own slope, so the parent gets the arrived blame times the output.
        """
        out = Tensor(np.exp(self.data), parents=(self,))

        def backward() -> None:
            self.grad += out.grad * out.data

        out._backward = backward
        return out

    def log(self) -> Tensor:
        """Return the natural log of self, element by element.

        The slope of log(x) is 1/x. Only defined for positive values.
        """
        out = Tensor(np.log(self.data), parents=(self,))

        def backward() -> None:
            self.grad += out.grad / self.data

        out._backward = backward
        return out

    def tanh(self) -> Tensor:
        """Return tanh of self, element by element, squashed into (-1, 1).

        The slope is 1 - tanh(x)**2, and tanh(x) is already stored as the output.
        """
        out = Tensor(np.tanh(self.data), parents=(self,))

        def backward() -> None:
            self.grad += out.grad * (1 - out.data**2)

        out._backward = backward
        return out

    def _parents_first(self) -> list[Tensor]:
        """List every tensor behind self once, each one after its parents.

        Uses its own stack, not recursion, so long chains don't overflow.
        """
        order = []
        seen = set()
        to_do = [(self, False)]  # (tensor, are its parents already listed?)
        while to_do:
            node, is_done = to_do.pop()
            if is_done:
                order.append(node)
            else:
                if node in seen:
                    continue
                seen.add(node)
                to_do.append((node, True))
                for parent in node.parents:
                    to_do.append((parent, False))
        return order

    def backward(self, seed: ArrayLike | None = None) -> None:
        """Send gradients to everything that made this tensor.

        seed is the gradient arriving at self. It may be left out only if self
        holds exactly one number, and then it is 1.

        Gradients on starting tensors add up across calls until zero_grad().
        Gradients on in-between tensors are cleared at the start of each call.

        Raises:
            ValueError: seed is missing for more than one number, or its shape
                differs from self.
        """
        if seed is None:
            if self.data.size != 1:
                raise ValueError("seed is required when there is more than one number")
            seed = np.ones_like(self.data)
        if np.shape(seed) != self.shape:
            raise ValueError("seed shape does not match")
        order = self._parents_first()
        for node in order:
            if node.parents:
                node.zero_grad()
        self.grad += seed
        for node in reversed(order):
            node._backward()

    def zero_grad(self) -> None:
        """Reset this tensor's grad to zeros."""
        self.grad = np.zeros_like(self.data)

    def softmax(self, axis: int = -1) -> Tensor:
        exp=(self-self.data.max(axis=axis,keepdims=True)).exp()
        out=exp/exp.sum(axis=axis,keepdims=True)
        return out

    def __getitem__(self, index: int | slice | tuple | list[int] | np.ndarray) -> Tensor:
        """Return self[index].

        The gradient goes back only to the positions that were picked.
        Positions that were not picked get nothing.
        """
        out=Tensor(self.data[index],parents=(self,))
        def backward()-> None:
            np.add.at(self.grad,index,out.grad)
        out._backward = backward
        return out
    
def concat(tensors: list[Tensor], axis: int) -> Tensor:
    """Join tensors end to end along axis.

    The gradient is cut into the same pieces, and each tensor gets its own back.
    """
    data=[tensor.data for tensor in tensors]
    out=Tensor(np.concatenate(data,axis=axis),parents=tuple(tensors))
    sizes=[x.shape[axis] for x in data]
    cuts=np.cumsum(sizes)[:-1]
    
    def backward()->None:
        grads=np.split(out.grad,cuts,axis=axis)
        for tensor,grad in zip(tensors,grads):
            tensor.grad+=grad
    out._backward=backward
    return out
