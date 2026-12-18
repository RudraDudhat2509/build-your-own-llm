# scalar

The first version of the autograd engine, attention and a small character-level
model, written in plain Python with no NumPy. Every number is its own object, so
it is slow, but every step is easy to read.

It is kept as the reference that the array version in [`tinyllm`](../tinyllm) is
checked against:

- `tests/engine/test_gradcheck.py` runs 200 random expressions through both
  engines and compares the gradients
- `tests/nn/test_matches_old_attention.py` compares the new attention with
  `attention.py` here, with and without the mask

A 64 x 64 matrix multiply takes 682 ms here and 0.072 ms on the array engine,
which is why `tinyllm` was rebuilt on arrays.

## Files

| File | What it is |
|---|---|
| `value.py` | `Value`, one number that remembers how it was made, with `+`, `*`, `-`, `/`, `**`, `tanh`, `exp`, `log` and `backward()` |
| `attention.py` | `softmax`, scaled dot-product attention and the causal mask, on lists of floats |
| `charmlp.py` | a character vocabulary, softmax cross-entropy and a small character-level `CharMLP` |
| `transformer.py` | `init_linear` and `linear`, the first piece of a transformer block |
| `test_*.py` | the tests for each file |

## Usage

```python
from value import Value

a, b, c = Value(2), Value(-3), Value(10)
d = a * b + c
d.backward()
print(d.data, a.grad, b.grad, c.grad)  # 4 -3 2 1
```

## Running tests

```
cd scalar
python -m pytest
```
