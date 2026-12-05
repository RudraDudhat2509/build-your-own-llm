# Array Engine (Milestone 1) Implementation Plan

> **How this plan is executed:** Rudra writes every implementation. Claude
> writes the lesson notebook, the stub and the failing tests for one task at a
> time, then reviews. Rudra commits in his own words. Do not hand this plan to
> agents to implement.

**Goal:** An array autograd engine in `tinyllm/engine/` that can train a small
network, with gradients proven correct.

**Architecture:** A `Tensor` wraps an array, remembers its parents and a local
backward rule, and `backward()` walks the graph in reverse order. The array
library sits behind one module so NumPy can be swapped for CuPy.

**Tech Stack:** Python 3.12, NumPy 1.26, pytest, Jupyter. PyTorch only as the
answer checker in `lessons/`.

**Spec:** `docs/superpowers/specs/2026-12-05-tool-call-llm-design.md`

## Global Constraints

- No PyTorch import inside `tinyllm/` or `tests/`.
- Bad input raises `ValueError` with a short message.
- One concept per notebook; every notebook runs top to bottom before handover,
  including while the function is still unwritten.
- The old component folders are not edited.
- Run tests from the repo root.

## Review Focus

- The same tensor used twice (`a + a`): gradients add up. Test in task 2.
- Broadcasting on either side, including scalars: grad has the parent's shape.
  Tests in tasks 1 to 4.
- A graph thousands of steps deep: `backward()` must not hit Python's recursion
  limit. Test in task 2.
- Integer input such as `Tensor([1, 2])`: stored as float, so gradients are not
  truncated. Test in task 2.
- Large logits or zero probability: softmax and cross entropy give no `nan` or
  `inf`. Test in task 6.

## Tasks

Every task follows the same steps:

- [ ] Claude: notebook, stub raising `NotImplementedError`, failing tests
- [ ] Rudra: answer the check question in the notebook
- [ ] Rudra: implement until `pytest tests/engine/<file> -v` passes
- [ ] Claude: review; Rudra explains it back, then commits

### Task 1: Undoing broadcasting (`lessons/01_unbroadcast.ipynb`)

**Files:** `tinyllm/engine/broadcast.py`, `tests/engine/test_broadcast.py`

**Produces:** `unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray`

**Proves:** result has exactly `shape`; new array, input untouched; shapes that
could not have broadcast raise `ValueError`.

### Task 2: Tensor, add, backward (`lessons/02_tensor_add.ipynb`)

**Files:** `tinyllm/engine/tensor.py`, `tests/engine/test_tensor.py`

**Consumes:** `unbroadcast`

**Produces:** `Tensor(data)` with `.data`, `.grad`, `.shape`,
`__add__`, `__radd__`, `backward() -> None`, `zero_grad() -> None`

**Proves:**
- `a + a` gives `a.grad == 2`
- `(2,3) + (3,)` gives `b.grad == [2,2,2]` after backward on a seed of ones
- 5000 chained additions run without `RecursionError`
- `Tensor([1, 2]).data.dtype` is a float type
- `backward()` on a non-scalar raises `ValueError`

Task 2 tests seed through a helper `sum()` only once task 5 exists; until then
`backward(seed: np.ndarray | None = None)` accepts a seed of the same shape.

### Task 3: Multiply, negate, subtract, divide, power (`lessons/03_elementwise.ipynb`)

**Files:** modify `tensor.py`; `tests/engine/test_elementwise.py`

**Produces:** `__mul__`, `__rmul__`, `__neg__`, `__sub__`, `__rsub__`,
`__truediv__`, `__rtruediv__`, `__pow__(k: float)`

**Proves:** each matches a numerical gradient to `1e-5`, with broadcasting.

### Task 4: Matrix multiply (`lessons/04_matmul.ipynb`)

**Produces:** `__matmul__`, for 2D and batched inputs with broadcast batch dims

**Proves:** `(4,2,3) @ (3,5)` gives grads of shapes `(4,2,3)` and `(3,5)`;
1D input raises `ValueError`.

### Task 5: Reshaping and reducing (`lessons/05_shapes.ipynb`)

**Produces:** `sum(axis=None, keepdims=False)`, `mean(axis=None, keepdims=False)`,
`reshape(*shape)`, `transpose(*axes)`

**Proves:** numerical gradients for every `axis` and `keepdims` combination.

### Task 6: Nonlinearities and loss (`lessons/06_softmax_loss.ipynb`)

**Produces:** `exp()`, `log()`, `tanh()`, `softmax(axis=-1)`,
`cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor` in
`tinyllm/engine/loss.py`

**Proves:** logits of `[1000.0, 0.0]` give finite loss and grads; gradient equals
probabilities minus one-hot, divided by batch size.

### Task 7: Lookup and join (`lessons/07_index_concat.ipynb`)

**Produces:** `__getitem__(index)`, `concat(tensors: list[Tensor], axis: int) -> Tensor`

**Proves:** a row picked twice receives twice the gradient.

### Task 8: Proof and GPU swap (`lessons/08_proof.ipynb`)

**Files:** `tinyllm/engine/backend.py`, `tinyllm/engine/gradcheck.py`

**Produces:** `xp` (the array module), `use(name: str) -> None` for `"numpy"` or
`"cupy"`, `gradcheck(fn, inputs: list[Tensor], eps=1e-6) -> float`

**Proves:** matches `autograd-engine/value.py` on 200 random expressions; a small
network's loss drops by over 90%; the same tests pass on CuPy where a GPU exists.
