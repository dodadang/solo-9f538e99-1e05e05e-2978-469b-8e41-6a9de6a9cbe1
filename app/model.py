"""Explicit-op small classifier with residual skips and dropout.

Every op is executed individually so a checkpointing schedule can decide which
activations to retain after the first forward pass and which to rebuild.
Dropout masks are *stateless*: mask(layer) = f(seed, layer).  A replay of the
same layer therefore reproduces the first-pass mask bit-for-bit without the
mask having to be stored, which keeps retained-byte accounting honest.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .data import FEATURE_DIM, N_CLASSES, N_BATCH

# ---------------------------------------------------------------------------
# Layer topology
# ---------------------------------------------------------------------------
# op id : kind : width
#   0   Linear(20 -> 32)
#   1   ReLU
#   2   Dropout(0.10)
#   3   Linear(32 -> 32)
#   4   ReLU
#   5   Dropout(0.10)
#   6   Linear(32 -> 32)
#   7   Dropout(0.10)
#   8   Add residual (reads activation of op 2)
#   9   ReLU
#  10   Linear(32 -> 16)
#  11   ReLU
#  12   Dropout(0.05)
#  13   Linear(16 -> 3)
HIDDEN = 32
LAYER_WIDTHS = (32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 16, 16, N_CLASSES)
N_OPS = len(LAYER_WIDTHS)
RESIDUAL_OPS = {8: 2}          # add-op -> activation op it reads
IMPLICIT_RETAINED = (2,)       # residual source must stay resident (cheap)

OP_KINDS = (
    "linear", "relu", "dropout", "linear", "relu", "dropout", "linear",
    "dropout", "add", "relu", "linear", "relu", "dropout", "linear",
)
OP_PARAM_NAMES = {
    0: ("W0", "b0"), 3: ("W1", "b1"), 6: ("W2", "b2"), 10: ("W3", "b3"),
    13: ("W4", "b4"),
}
DROPOUT_P = {2: 0.10, 5: 0.10, 7: 0.10, 12: 0.05}
INPUT_OP = -1  # pseudo-op index for the batch input


def init_params(seed: int) -> dict[str, np.ndarray]:
    """Weights are a pure function of the seed, so baseline and all schemes
    (and separate API calls) use bit-identical parameters."""
    ss = np.random.SeedSequence([seed, 0x5EED])
    g = np.random.default_rng(ss)
    p: dict[str, np.ndarray] = {}
    shapes = {
        0: (FEATURE_DIM, HIDDEN), 3: (HIDDEN, HIDDEN),
        6: (HIDDEN, HIDDEN), 10: (HIDDEN, 16), 13: (16, N_CLASSES),
    }
    for i, shape in shapes.items():
        fan_in = shape[0]
        p[OP_PARAM_NAMES[i][0]] = g.standard_normal(shape) * np.sqrt(2.0 / fan_in)
        p[OP_PARAM_NAMES[i][1]] = np.zeros(shape[1], dtype=np.float64)
    return p


def dropout_mask(seed: int, op_index: int, shape: tuple[int, ...]) -> np.ndarray:
    """Deterministic keep-mask for a dropout op (float64 1.0 / 0.0)."""
    ss = np.random.SeedSequence([seed, 0xD0D0, op_index])
    keep = np.random.default_rng(ss).random(shape) >= DROPOUT_P[op_index]
    return keep.astype(np.float64)


# ---------------------------------------------------------------------------
# Per-op forward / backward
# ---------------------------------------------------------------------------
@dataclass
class OpCache:
    kind: str
    op_index: int
    x: np.ndarray | None = None
    mask: np.ndarray | None = None
    scale: float = 1.0
    width: int = 0


def op_forward(op: int, x: np.ndarray, params: dict[str, np.ndarray], seed: int,
               act_of: Any, mask: np.ndarray | None = None) -> tuple[np.ndarray, OpCache]:
    kind = OP_KINDS[op]
    width = LAYER_WIDTHS[op]
    cache = OpCache(kind=kind, op_index=op, width=width)
    if kind == "linear":
        wn, bn = OP_PARAM_NAMES[op]
        y = x @ params[wn] + params[bn]
        cache.x = x
    elif kind == "relu":
        y = np.maximum(x, 0.0)
        cache.x = x
    elif kind == "dropout":
        p = DROPOUT_P[op]
        if mask is None:
            mask = dropout_mask(seed, op, x.shape)
        scale = 1.0 / (1.0 - p)
        y = x * mask * scale
        cache.mask = mask
        cache.scale = scale
    elif kind == "add":
        residual = RESIDUAL_OPS[op]
        y = x + act_of(residual)
    else:  # pragma: no cover
        raise ValueError(f"unknown op kind {kind}")
    return y, cache


def op_backward(op: int, dy: np.ndarray, cache: OpCache,
                params: dict[str, np.ndarray], gparams: dict[str, np.ndarray]) -> list[tuple[int, np.ndarray]]:
    """Return list of (activation_index, gradient_contribution) pairs."""
    kind = cache.kind
    if kind == "linear":
        wn, bn = OP_PARAM_NAMES[op]
        gparams[wn][...] += cache.x.T @ dy
        gparams[bn][...] += dy.sum(axis=0)
        return [(op - 1, dy @ params[wn].T)]
    if kind == "relu":
        return [(op - 1, dy * (cache.x > 0.0))]
    if kind == "dropout":
        return [(op - 1, dy * cache.mask * cache.scale)]
    if kind == "add":
        residual = RESIDUAL_OPS[op]
        return [(op - 1, dy), (residual, dy)]
    raise ValueError(f"unknown op kind {kind}")  # pragma: no cover


# ---------------------------------------------------------------------------
# Loss head (cross entropy, in-place on logits)
# ---------------------------------------------------------------------------
def softmax_xent(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = float(-np.log(p[np.arange(n), y] + 1e-300).mean())
    dlogits = p.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return loss, dlogits


def flatten_grads(g: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([g[k].ravel() for k in ("W0", "b0", "W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")])


def act_bytes(width: int) -> int:
    return N_BATCH * width * np.dtype(np.float64).itemsize


def mask_bytes(shape: tuple[int, ...]) -> int:
    return int(np.prod(shape)) * np.dtype(np.float64).itemsize
