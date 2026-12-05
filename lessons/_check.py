"""Answer checker for the lessons. Uses PyTorch, so it shows results, not your solution."""
import numpy as np
import torch


def expected_unbroadcast(grad, shape):
    x = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
    x.broadcast_to(grad.shape).backward(torch.tensor(np.array(grad, dtype=np.float64)))
    return x.grad.numpy()


def compare(fn, expected_fn, *args):
    expected = expected_fn(*args)
    print("expected", expected.shape, "\n", expected)
    try:
        got = fn(*args)
    except NotImplementedError:
        print("\nyours: not written yet")
        return
    except Exception as e:
        print(f"\nyours raised {type(e).__name__}: {e}")
        return
    print("\nyours", getattr(got, "shape", type(got).__name__), "\n", got)
    ok = isinstance(got, np.ndarray) and got.shape == expected.shape and np.allclose(got, expected)
    print("\nMATCH" if ok else "\nMISMATCH")
