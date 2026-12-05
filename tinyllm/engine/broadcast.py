"""Undo NumPy broadcasting on the way back. Lesson: lessons/01_unbroadcast.ipynb"""
import numpy as np


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum grad down to shape, the shape of the array before it was broadcast.

    Rules:
      - the result has exactly this shape
      - the result is a new array; grad is not changed
      - ValueError if an array of `shape` could not broadcast to grad.shape
    """
    np.broadcast_to(np.zeros(shape),grad.shape)
    extra=len(grad.shape)-len(shape)
    step1=np.sum(grad,axis=tuple(range(0,extra)))
    for i,size in enumerate(shape):
        if size==1:
          step1=np.sum(step1,axis=i, keepdims=True)
    return np.array(step1)
        
