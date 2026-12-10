"""The array version of Value."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from tinyllm.engine.broadcast import unbroadcast


class Tensor:
    """An array that remembers what made it, so gradients can flow back."""

    __array_priority__ = 100  # makes `ndarray + Tensor` call our __radd__

    def __init__(self, data: ArrayLike, parents: tuple[Tensor, ...] = ()) -> None:
        """Store data as a float array, a zero grad of the same shape, and the parents.

        Also set self._backward to a function that does nothing.
        """
        self.data=np.array(data, dtype=float)
        self.grad=np.zeros_like(self.data)
        self.parents=parents
        self._backward=lambda: None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        """Return self + other. other may be a Tensor, number or array."""
        if not isinstance(other,Tensor):
            other=Tensor(other)
        out=Tensor(self.data+other.data,parents=(self,other))
        def backward() -> None:
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad+=unbroadcast(out.grad,other.shape)
        out._backward=backward
        return out

    def __radd__(self, other: ArrayLike) -> Tensor:
        """Return other + self."""
        return self+other

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        """Return self * other. other may be a Tensor, number or array."""
        if not isinstance(other, Tensor):
            other=Tensor(other)
        out=Tensor(self.data*other.data,(self,other))
        def backward()->None:
            self.grad+=unbroadcast(other.data*out.grad,self.shape)
            other.grad+=unbroadcast(self.data*out.grad,other.shape)
        out._backward=backward
        return out

    def __rmul__(self, other):
        """Returns other*self"""
        return self*other
    
    def __neg__(self):
        return self * (-1)

    def __sub__(self,other):
        if not isinstance(other,Tensor):
            other=Tensor(other)
        return self + (-1)*other

    def __rsub__(self,other):
        return -1*self +other

    def __pow__(self, k: float) -> Tensor:
        out=Tensor(self.data**k,(self,))
        def backward():
            self.grad+=unbroadcast(out.grad*k*(self.data**(k-1)),self.shape)
        out._backward=backward
        return out

    def __truediv__(self, other: Tensor | ArrayLike) -> Tensor:
        if not isinstance(other,Tensor):
           other=Tensor(other)
        return self*(other**(-1))

    def __rtruediv__(self, other: ArrayLike) -> Tensor:
        return (self**(-1))*other
    
    def _parents_first(self)-> list[Tensor]:
            order=[]
            seen=set()
            to_do=[(self,False)]
            while to_do:
                node,is_done=to_do.pop()
                if is_done:
                    order.append(node)
                else:
                    if node in seen:
                        continue
                    seen.add(node)
                    to_do.append((node,True))
                    for parent in node.parents:
                        to_do.append((parent,False))
            return order
    
    def backward(self, seed: ArrayLike | None = None) -> None:
        """Send gradients to everything that made this tensor.

        seed is the grad arriving at self. Rules:
          - seed None is allowed only if self holds exactly one number (use ones)
          - ValueError if seed is None otherwise, or its shape differs from self
          - must work on graphs thousands of steps deep (no recursion)
          - calling it twice adds each gradient to the starting tensors twice, not more
        """
        if seed is None:
            if self.data.size != 1:
                raise ValueError("seed is required when there is more than one number")
            seed = np.ones_like(self.data)
        if np.shape(seed) != self.shape:
            raise ValueError("seed shape does not match")
        order=self._parents_first()
        for node in order:
            if node.parents:
                node.zero_grad()
        self.grad += seed
        for node in reversed(order):
            node._backward()


    def zero_grad(self) -> None:
        """Reset this tensor's grad to zeros."""
        self.grad=np.zeros_like(self.data)
