"""The new array attention must give the same numbers as the old pure-Python one."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tinyllm.engine.tensor import Tensor
from tinyllm.nn.attention import attention
from tinyllm.nn.mask import causal_mask

_path = Path(__file__).resolve().parents[2] / "tiny-transformer" / "attention.py"
_spec = importlib.util.spec_from_file_location("old_attention", _path)
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("n_words,d", [(1, 1), (3, 2), (6, 8), (10, 16)])
def test_matches_old_attention(seed, n_words, d):
    rng = np.random.default_rng(seed)
    q, k, v = (rng.normal(size=(n_words, d)) for _ in range(3))
    want_out, want_w = old.attention(q.tolist(), k.tolist(), v.tolist())
    out, weights = attention(Tensor(q), Tensor(k), Tensor(v))
    np.testing.assert_allclose(out.data, want_out, atol=1e-9)
    np.testing.assert_allclose(weights.data, want_w, atol=1e-9)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("n_words,d", [(1, 1), (3, 2), (6, 8), (10, 16)])
def test_matches_old_masked_attention(seed, n_words, d):
    rng = np.random.default_rng(seed)
    q, k, v = (rng.normal(size=(n_words, d)) for _ in range(3))
    mask = causal_mask(n_words)
    want_out, want_w = old.masked_attention(q.tolist(), k.tolist(), v.tolist(), mask.tolist())
    out, weights = attention(Tensor(q), Tensor(k), Tensor(v), mask=mask)
    np.testing.assert_allclose(out.data, want_out, atol=1e-9)
    np.testing.assert_allclose(weights.data, want_w, atol=1e-9)
