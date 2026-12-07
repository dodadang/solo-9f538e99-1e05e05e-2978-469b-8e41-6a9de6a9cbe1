"""Gradient-checkpointing simulator: retention plans under a byte budget.

Accounting rules
----------------
* Resident bytes are float64 activation buffers and dropout masks that are live
  at the same time.
* The batch input (activation -1), the logits (activation N_OPS-1) and the
  logits gradient are always resident; all are charged.
* A *retained* op i keeps activation i from the first forward pass until the
  backward pass that consumes it.
* Dropout masks are never retained by a plan: mask(seed, op) is a pure function,
  so replay regenerates it and the digest is checked against the first pass.
  A regenerated mask is charged as a temporary.
* Recomputed activations stay live for the whole recomputed segment because
  backward through that segment consumes them; they are charged.
* Parameter gradients are not activations and are not charged.
* The residual source (activation 2, read by the add op) must be live when the
  add runs.  If a plan does not retain it, it is retained implicitly and
  charged; the implicit set is reported per scheme.
* A *scheme* is stopped the moment any allocation would exceed the budget; its
  peak, phase, op and overage are reported.  Other schemes continue.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .data import FEATURE_DIM, N_BATCH, X_BATCH, Y_BATCH, N_CLASSES
from .model import (
    INPUT_OP, LAYER_WIDTHS, N_OPS, OP_KINDS, RESIDUAL_OPS, DROPOUT_P,
    OpCache, act_bytes, dropout_mask, flatten_grads, init_params,
    mask_bytes, op_backward, op_forward, softmax_xent,
)

LOGITS_OP = N_OPS - 1
GRAD_BYTES = N_BATCH * N_CLASSES * np.dtype(np.float64).itemsize


def mask_digest(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


class BudgetExceeded(RuntimeError):
    def __init__(self, phase: str, op_index: int, attempted: int, budget: int, what: str):
        super().__init__(what)
        self.phase = phase
        self.op_index = op_index
        self.attempted = attempted
        self.budget = budget
        self.what = what


class Tracker:
    """Exact peak accounting for named resident buffers."""

    def __init__(self, budget: int):
        self.budget = int(budget)
        self.phase = "first_forward"
        self.resident: dict[Any, int] = {}
        self.bytes = 0
        self.peak = 0

    def alloc(self, key: Any, nbytes: int, op_index: int, what: str) -> None:
        if key in self.resident:
            raise AssertionError(f"double alloc {key!r}")
        attempted = self.bytes + nbytes
        self.peak = max(self.peak, attempted)
        if attempted > self.budget:
            raise BudgetExceeded(self.phase, op_index, attempted, self.budget, what)
        self.resident[key] = nbytes
        self.bytes = attempted

    def free(self, key: Any) -> None:
        self.bytes -= self.resident.pop(key)


def _cache(op: int, x: np.ndarray | None, mask: np.ndarray | None) -> OpCache:
    kind = OP_KINDS[op]
    c = OpCache(kind=kind, op_index=op, width=LAYER_WIDTHS[op])
    if kind in ("linear", "relu"):
        c.x = x
    if kind == "dropout":
        c.mask = mask
        c.scale = 1.0 / (1.0 - DROPOUT_P[op])
    return c


def _accumulate(target: dict[int, np.ndarray], a: int, v: np.ndarray) -> None:
    target[a] = target[a] + v if a in target else v


def baseline_gradient(seed: int) -> tuple[np.ndarray, float, int]:
    """Full retention, no recompute, charged with the same rules as schemes
    (infinite budget).  Returns gradient, loss and peak bytes."""
    params = init_params(seed)
    tracker = Tracker(10**30)  # reference run is not clipped
    acts: dict[int, np.ndarray] = {}
    masks: dict[int, np.ndarray] = {}

    tracker.alloc(("act", INPUT_OP), act_bytes(FEATURE_DIM), INPUT_OP, "batch input")
    acts[INPUT_OP] = X_BATCH.copy()
    for i in range(N_OPS):
        mask = None
        if OP_KINDS[i] == "dropout":
            mask = dropout_mask(seed, i, acts[i - 1].shape)
            masks[i] = mask
        y, _ = op_forward(i, acts[i - 1], params, seed, acts.__getitem__, mask)
        tracker.alloc(("act", i), act_bytes(LAYER_WIDTHS[i]), i, f"activation {i}")
        acts[i] = y
    tracker.alloc(("dlogits",), GRAD_BYTES, LOGITS_OP, "logits gradient")

    loss, dlogits = softmax_xent(acts[LOGITS_OP], Y_BATCH)
    grads = {k: np.zeros_like(v) for k, v in params.items()}
    g: dict[int, np.ndarray] = {LOGITS_OP: dlogits}
    tracker.phase = "backward"
    for j in range(LOGITS_OP, -1, -1):
        if OP_KINDS[j] == "dropout":
            # Same rule as schemes: a dropout mask needed for backward is
            # regenerated and charged as a temporary.
            tracker.alloc(("tmpmask", j), mask_bytes(masks[j].shape), j,
                          f"dropout mask regeneration for op {j}")
        cache = _cache(j, acts.get(j - 1), masks.get(j))
        for a, v in op_backward(j, g[j], cache, params, grads):
            _accumulate(g, a, v)
        if OP_KINDS[j] == "dropout":
            tracker.free(("tmpmask", j))
    return flatten_grads(grads), loss, tracker.peak


def run_scheme(seed: int, budget: int, retained_ops: list[int],
               baseline_grad: np.ndarray) -> dict[str, Any]:
    params = init_params(seed)
    tracker = Tracker(budget)
    requested = sorted({int(i) for i in retained_ops})
    retained = set(requested) - {INPUT_OP}
    if any(i < -1 or i >= N_OPS for i in requested):
        bad = sorted(i for i in requested if i < -1 or i >= N_OPS)
        valid = sorted(i for i in requested if -1 <= i < N_OPS)
        return _failure(requested, valid, [], tracker, budget,
                        {"reason": "invalid_retained_op", "message":
                         f"retained_ops out of range [-1, {N_OPS - 1}]: {bad}"},
                        first_pass_masks={}, calls=0, checked={})

    residual_sources = set(RESIDUAL_OPS.values())
    implicit = sorted(residual_sources - retained)
    effective = sorted(retained | {-1, LOGITS_OP} | residual_sources)

    first_masks: dict[int, str] = {}
    checked: dict[int, str] = {}
    acts: dict[int, np.ndarray] = {}
    recomputed_ops = 0           # every layer forward re-executed during replay
    loss = None

    # ------------------------------ first forward -------------------------
    try:
        acts[INPUT_OP] = X_BATCH.copy()
        tracker.alloc(("act", INPUT_OP), act_bytes(FEATURE_DIM), INPUT_OP, "batch input")
        for i in range(N_OPS):
            mask = None
            if OP_KINDS[i] == "dropout":
                # Generate once, digest it, and reuse it for the forward: no
                # hidden second generation inside the first pass.
                mask = dropout_mask(seed, i, (N_BATCH, LAYER_WIDTHS[i]))
                first_masks[i] = mask_digest(mask)
            y, _ = op_forward(i, acts[i - 1], params, seed, acts.__getitem__, mask)
            tracker.alloc(("act", i), act_bytes(LAYER_WIDTHS[i]), i, f"activation {i}")
            acts[i] = y
            if i - 1 not in effective:
                tracker.free(("act", i - 1))
                del acts[i - 1]
        tracker.alloc(("dlogits",), GRAD_BYTES, LOGITS_OP, "logits gradient")
        loss, dlogits = softmax_xent(acts[LOGITS_OP], Y_BATCH)
    except BudgetExceeded as exc:
        return _failure(requested, effective, implicit, tracker, budget,
                        _budget_failure(exc), first_masks, 0, loss, checked=checked)

    # ------------------------------- backward -----------------------------
    tracker.phase = "backward"
    grads = {k: np.zeros_like(v) for k, v in params.items()}
    g: dict[int, np.ndarray] = {LOGITS_OP: dlogits}
    checkpoints = set(effective)

    def regenerate(op: int) -> np.ndarray:
        mask = dropout_mask(seed, op, (N_BATCH, LAYER_WIDTHS[op]))
        checked[op] = mask_digest(mask)
        return mask

    try:
        i = LOGITS_OP
        while i >= 0:
            if (i - 1) in checkpoints:
                # Standalone: op i's input is already resident.
                mask = None
                if OP_KINDS[i] == "dropout":
                    mask = regenerate(i)
                    tracker.alloc(("tmpmask", i), mask_bytes(mask.shape), i,
                                  f"dropout mask regeneration for op {i}")
                cache = _cache(i, acts.get(i - 1), mask)
                for a, v in op_backward(i, g[i], cache, params, grads):
                    _accumulate(g, a, v)
                if mask is not None:
                    tracker.free(("tmpmask", i))
                i -= 1
                continue

            # Segment: recompute c+1 .. i-1, then backward i .. c+1.
            c = max(k for k in checkpoints if k < i - 1)
            seg_acts: dict[int, np.ndarray] = {}
            seg_masks: dict[int, np.ndarray] = {}
            try:
                for j in range(c + 1, i):
                    mask = None
                    if OP_KINDS[j] == "dropout":
                        mask = regenerate(j)
                        seg_masks[j] = mask
                        tracker.alloc(("rmask", j), mask_bytes(mask.shape), j,
                                      f"recomputed dropout mask for op {j}")
                    y, _ = op_forward(j, (acts[c] if j - 1 == c else seg_acts[j - 1]),
                                      params, seed,
                                      lambda a: acts[a] if a in acts else seg_acts[a],
                                      mask)
                    recomputed_ops += 1
                    seg_acts[j] = y
                    tracker.alloc(("ract", j), act_bytes(LAYER_WIDTHS[j]), j,
                                  f"recomputed activation {j}")

                for j in range(i, c, -1):
                    # Recomputed range is c+1..i-1, so op i's input is either
                    # the last recomputed activation or the checkpoint c.
                    x = seg_acts[j - 1] if j - 1 > c else acts[c]
                    if j == i and OP_KINDS[j] == "dropout":
                        # Top dropout op's input was not replayed, so its mask
                        # must be regenerated: charge + count a forward call.
                        mask = regenerate(j)
                        tracker.alloc(("tmpmask", j), mask_bytes(mask.shape), j,
                                      f"dropout mask regeneration for op {j}")
                    else:
                        mask = seg_masks.get(j)
                    cache = _cache(j, x, mask)
                    for a, v in op_backward(j, g[j], cache, params, grads):
                        _accumulate(g, a, v)
                    if ("rmask", j) in tracker.resident:
                        tracker.free(("rmask", j))
                    if ("tmpmask", j) in tracker.resident:
                        tracker.free(("tmpmask", j))
            finally:
                for key in list(tracker.resident):
                    if isinstance(key, tuple) and key[0] in ("ract", "rmask", "tmpmask"):
                        tracker.free(key)
            i = c
    except BudgetExceeded as exc:
        return _failure(requested, effective, implicit, tracker, budget,
                        _budget_failure(exc), first_masks, recomputed_ops, loss,
                        checked=checked)

    grad = flatten_grads(grads)
    abs_diff = float(np.max(np.abs(grad - baseline_grad)))
    denom = np.maximum(np.abs(baseline_grad), 1e-12)
    rel_diff = float(np.max(np.abs(grad - baseline_grad) / denom))
    mask_ok = all(checked[k] == first_masks[k] for k in checked)
    return {
        "status": "ok",
        "retained_ops": requested,
        "effective_retained_ops": effective,
        "implicit_residual_retained_ops": implicit,
        "retained_bytes": int(act_bytes(FEATURE_DIM) + sum(act_bytes(LAYER_WIDTHS[k]) for k in effective if k >= 0)),
        "peak_bytes": int(tracker.peak),
        "budget_bytes": int(budget),
        "within_budget": True,
        "extra_forward_layer_calls": int(recomputed_ops),
        "mask_replay": {"layers_checked": sorted(checked),
                        "digests_match_first_pass": bool(mask_ok),
                        "first_pass_digests": {str(k): v for k, v in sorted(first_masks.items())}},
        "gradient_check": {"max_abs_diff": abs_diff, "max_rel_diff": rel_diff,
                           "allclose": bool(np.allclose(grad, baseline_grad, rtol=1e-11, atol=1e-12)),
                           "rtol": 1e-11, "atol": 1e-12},
        "loss": float(loss),
        "gradient_l2_norm": float(np.linalg.norm(grad)),
        "failure": None,
    }


def _budget_failure(exc: BudgetExceeded) -> dict:
    return {
        "reason": "budget_exceeded",
        "message": (f"stopped in {exc.phase}: allocating {exc.what} would raise resident "
                    f"memory to {exc.attempted} bytes, {exc.attempted - exc.budget} over "
                    f"the {exc.budget}-byte budget"),
        "phase": exc.phase,
        "op_index": int(exc.op_index),
        "attempted_bytes": int(exc.attempted),
        "budget_bytes": int(exc.budget),
        "over_by_bytes": int(exc.attempted - exc.budget),
    }


def _failure(requested, effective, implicit, tracker, budget, failure, first_pass_masks,
             calls, loss=None, checked=None):
    checked = checked or {}
    # Masks verified before the cut-off still count; an incomplete replay is
    # reported as a partial agreement, never as a pass.
    partial_ok = (all(checked[k] == first_pass_masks[k] for k in checked)
                  if checked else None)
    return {
        "status": "budget_exceeded" if failure["reason"] == "budget_exceeded" else "invalid",
        "retained_ops": requested,
        "effective_retained_ops": sorted(effective),
        "implicit_residual_retained_ops": implicit,
        "retained_bytes": int(act_bytes(FEATURE_DIM) + sum(
            act_bytes(LAYER_WIDTHS[k]) for k in effective if isinstance(k, int) and 0 <= k < N_OPS)),
        "peak_bytes": int(tracker.peak),
        "budget_bytes": int(budget),
        "within_budget": False,
        "extra_forward_layer_calls": int(calls),
        "mask_replay": {"layers_checked": sorted(checked),
                        "digests_match_first_pass": partial_ok,
                        "first_pass_digests": {str(k): v for k, v in sorted(first_pass_masks.items())}},
        "gradient_check": None,
        "loss": None if loss is None else float(loss),
        "gradient_l2_norm": None,
        "failure": failure,
    }
