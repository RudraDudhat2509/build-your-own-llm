# build-your-own-llm

A small chat model that can call tools, built from scratch: my own autograd
engine first, then the layers, the transformer, training and serving.

you might ask why, even idk, ig im a masochist

**Where it stands:** the array engine is being built. There is no trained model yet.

## The current build: `tinyllm/`

An autograd engine for arrays, using only NumPy.

- `Tensor` with `+ - * /` and `**`, on either side of a plain number or array
- broadcasting, with gradients summed back to each input's shape
- `backward()` without recursion, so long chains don't crash

```python
from tinyllm.engine.tensor import Tensor

a = Tensor([2.0, 3.0])
b = Tensor(4.0)
out = a * b + a ** 2
out.backward([1.0, 1.0])

print(out.data)   # [12. 21.]
print(a.grad)     # [ 8. 10.]
print(b.grad)     # 5.0
```

## Roadmap

| # | Part | Status |
|---|---|---|
| 1 | Array engine | in progress: arithmetic done, matrix multiply, shapes and loss to go |
| 2 | Layers and attention | not started |
| 3 | Encoder-decoder transformer | not started |
| 4 | Data | not started |
| 5 | Training | not started |
| 6 | PyTorch baseline, kept separate, for comparison only | not started |
| 7 | Inference: KV cache, sampling, JSON constraints | not started |
| 8 | Chat and tool runtime: timeouts, retries, circuit breaker | not started |
| 9 | Serving and evals | not started |

## Earlier versions

Built before `tinyllm/`, one number at a time in plain Python. They still run,
and they stay as references.

| Folder | What it is | Tests |
|---|---|---|
| [`bpe-tokenizer`](bpe-tokenizer) | byte-pair encoding tokenizer | 9 |
| [`autograd-engine`](autograd-engine) | scalar backprop engine (`Value`) | 18 |
| [`tiny-transformer`](tiny-transformer) | attention, a character-level MLP, first transformer pieces | 97 |

These three started as separate repos and were merged here with `git subtree`,
so their commit history is intact.

Measured results for them are in [BENCHMARKS.md](BENCHMARKS.md). For example,
the scalar engine matches PyTorch gradients to 7e-15 on 200 random expression
graphs, and is 25x to 66x slower than PyTorch training a small network on 100
points.

## Running tests

Needs Python 3.12, NumPy and pytest.

```
python -m pytest tests                  # the current build

cd bpe-tokenizer && python -m pytest    # same for the other two folders
```
