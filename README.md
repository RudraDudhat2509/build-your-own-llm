# build-your-own-llm

A small chat model that can call tools, built from scratch: my own autograd
engine first, then the layers, the transformer, training and serving.

you might ask why, even idk, ig im a masochist

**Where it stands:** the array engine, the layers and the full encoder-decoder
transformer are done. The data is being planned ([plan](docs/superpowers/plans/2026-12-23-data.md)),
and the training loop comes after it. There is no trained chat model yet.

## Progress

| Part | Folder | Status | Tests |
|---|---|---|---|
| Tokenizer (byte-pair encoding) | [`bpe-tokenizer`](bpe-tokenizer) | done, comes back in the data part | 9 |
| Scalar version: autograd engine (`Value`), attention, character-level MLP | [`scalar`](scalar) | done, first version in plain Python, the answer key for the rebuild | 115 |
| 1. Array autograd engine | [`tinyllm/engine`](tinyllm/engine) | done | 197 |
| 2. Layers and attention | [`tinyllm/nn`](tinyllm/nn) | done | 166 |
| 3. Encoder-decoder transformer | [`tinyllm/nn`](tinyllm/nn) | done | 200 |
| 4. Data | [`tinyllm/data`](tinyllm/data) | in progress, [plan](docs/superpowers/plans/2026-12-23-data.md) written | 74 |
| 5. Training, on a GPU | | not started | |
| 6. PyTorch baseline, kept separate, for comparison only | | not started | |
| 7. Inference: KV cache, sampling, JSON constraints | | not started | |
| 8. Chat and tool runtime: timeouts, retries, circuit breaker | | not started | |
| 9. Serving and evals | | not started | |

The first two rows were built before `tinyllm/`. They started as three separate repos and
were merged here with `git subtree`, so their commit history is intact.

## The array engine

Reverse-mode autograd for arrays, on NumPy.

- arithmetic with broadcasting, and batched matrix multiply
- `sum`, `mean`, `reshape`, `transpose`, indexing, `concat`
- `exp`, `log`, `tanh`, a numerically stable `softmax` and `cross_entropy`
- `backward()` without recursion, so long chains don't crash
- a gradient checker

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

How I know it works:

- every operation is checked against slopes measured by finite differences
- it gives the same gradients as the scalar engine on 200 random expressions
- a small network trained on it learns XOR

## The layers

Built on the array engine, in `tinyllm/nn`.

- `Linear`, `Embedding` and `LayerNorm`
- scaled dot-product `attention`, with a causal mask
- `split_heads` and `merge_heads`
- `MultiHeadAttention`, for self-attention and for cross-attention
- `gelu` and `FeedForward`
- `EncoderBlock` and `DecoderBlock`, with residual shortcuts and pre-norm
- `Encoder`, `Decoder` and the full `Transformer`, ending in a score for every word in the vocabulary
- rotary position encoding (RoPE), so attention knows word order
- padding masks (`key_mask`), so padded batches work: the encoder and the decoder's look at the source both ignore padding

How I know it works:

- the attention gives the same numbers as the plain-Python version in `scalar`, with and without the mask
- the whole attention layer matches a plain NumPy version that uses its weights
- the gradients of every layer match slopes measured by finite differences
- changing a later word never changes the output for an earlier word
- shuffling the words changes the output only when RoPE is on
- the whole model learns to copy a few short sentences, loss 2.6 down to 0.01
- a padded source gives the same scores as the same sentence with no padding, to about 1e-9
- `masked_cross_entropy` ignores padded target words: adding more padding does not change the loss

## Benchmarks

Measured results for the first versions are in [BENCHMARKS.md](BENCHMARKS.md).
For example, the scalar engine matches PyTorch gradients to 7e-15 on 200 random
expression graphs, and is 25x to 66x slower than PyTorch training a small
network on 100 points.

## Running tests

Needs Python 3.12, NumPy and pytest.

```
python -m pytest tests                  # tinyllm

cd scalar && python -m pytest           # the plain-Python version
cd bpe-tokenizer && python -m pytest    # the tokenizer
```

if u read so far down, would appreciate a star !
