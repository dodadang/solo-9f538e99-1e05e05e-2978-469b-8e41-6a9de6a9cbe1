"""FastAPI app: submit retention schemes, get measured peak / replay results."""
from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .data import CLASS_NAMES, N_BATCH, N_CLASSES, N_FEATURES, X_BATCH, Y_BATCH
from .model import DROPOUT_P, LAYER_WIDTHS, N_OPS, OP_KINDS, RESIDUAL_OPS
from .runner import LOGITS_OP, baseline_gradient, run_scheme, act_bytes

DEFAULT_BUDGET = 95_000
DEFAULT_SEED = 20261206

app = FastAPI(
    title="Vibration QC Activation-Retention Lab",
    version="1.0.0",
    description=(
        "Submit activation-retention (checkpointing) schemes for a small "
        "residual+dropout vibration classifier.  Each scheme is run on the "
        "same weights and seed as a full-retention baseline; the API reports "
        "peak resident bytes (activations + masks, including recompute "
        "temporaries), extra forward layer calls and the maximum gradient "
        "difference vs the baseline.  Schemes that would exceed the shared "
        "byte budget stop at the offending allocation and report the reason; "
        "the remaining schemes still run."
    ),
)


class Scheme(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    retained_ops: list[int] = Field(
        ..., description="Op indices whose activations to keep from the first pass. -1 is the batch input."
    )

    @field_validator("retained_ops")
    @classmethod
    def _check_ops(cls, v: list[int]) -> list[int]:
        bad = sorted({i for i in v if i < -1 or i >= N_OPS})
        if bad:
            raise ValueError(f"retained_ops must be in [-1, {N_OPS - 1}]; got {bad}")
        return v


class SubmitRequest(BaseModel):
    budget_bytes: int = Field(DEFAULT_BUDGET, ge=1, le=10**9,
                              description="Shared byte budget for every scheme.")
    seed: int = Field(DEFAULT_SEED, ge=0, le=2**31 - 1,
                      description="Seed for weights and dropout; shared by all schemes and the baseline.")
    schemes: list[Scheme] = Field(..., min_length=1, max_length=64)


class BaselineOut(BaseModel):
    seed: int
    peak_bytes: int
    loss: float
    gradient_l2_norm: float
    retained_ops: list[int]
    stored_mask_digests: dict[str, str]


class ResultOut(BaseModel):
    name: str
    status: str
    retained_ops: list[int]
    effective_retained_ops: list[int]
    implicit_residual_retained_ops: list[int]
    retained_bytes: int
    peak_bytes: int
    budget_bytes: int
    within_budget: bool
    extra_forward_layer_calls: int
    mask_replay: dict[str, Any]
    gradient_check: dict[str, Any] | None
    loss: float | None
    gradient_l2_norm: float | None
    failure: dict[str, Any] | None


class SubmitResponse(BaseModel):
    budget_bytes: int
    seed: int
    baseline: BaselineOut
    results: list[ResultOut]


class TopologyOut(BaseModel):
    n_ops: int
    input_dim: int
    n_batch: int
    n_classes: int
    class_names: list[str]
    ops: list[dict[str, Any]]
    layer_bytes: dict[str, int]
    budget_default: int
    budget_hint: dict[str, int]


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/topology", response_model=TopologyOut)
def topology() -> TopologyOut:
    ops = []
    for i in range(N_OPS):
        entry: dict[str, Any] = {
            "op": i,
            "kind": OP_KINDS[i],
            "activation_bytes": act_bytes(LAYER_WIDTHS[i]),
            "activation_width": LAYER_WIDTHS[i],
        }
        if i in DROPOUT_P:
            entry["dropout_p"] = DROPOUT_P[i]
            entry["mask_bytes"] = act_bytes(LAYER_WIDTHS[i])
        if i in RESIDUAL_OPS:
            entry["residual_source_op"] = RESIDUAL_OPS[i]
        ops.append(entry)
    return TopologyOut(
        n_ops=N_OPS,
        input_dim=N_FEATURES,
        n_batch=N_BATCH,
        n_classes=N_CLASSES,
        class_names=list(CLASS_NAMES),
        ops=ops,
        layer_bytes={"input": act_bytes(N_FEATURES),
                     **{str(i): act_bytes(w) for i, w in enumerate(LAYER_WIDTHS)},
                     "logits_gradient": act_bytes(N_CLASSES)},
        budget_default=DEFAULT_BUDGET,
        budget_hint={
            "full_retention_peak_bytes": baseline_gradient(DEFAULT_SEED)[2],
            # Absolute lower bound: input + logits + logits gradient, plus one
            # recompute buffer and one mask temp.
            "hard_floor_bytes": (
                act_bytes(N_FEATURES) + act_bytes(LAYER_WIDTHS[LOGITS_OP])
                + act_bytes(N_CLASSES) + 2 * act_bytes(max(LAYER_WIDTHS))
            ),
        },
    )


@app.get("/samples")
def samples(limit: int = 5) -> dict[str, Any]:
    limit = max(1, min(limit, N_BATCH))
    return {
        "n_batch": N_BATCH,
        "n_features": N_FEATURES,
        "feature_names": ["rms", "peak", "crest", "kurtosis"] + [f"log_band_energy_{i}" for i in range(16)],
        "signal_fs_hz": 1000,
        "window_samples": 500,
        "preview": X_BATCH[:limit].round(6).tolist(),
        "labels": [CLASS_NAMES[int(c)] for c in Y_BATCH[:limit]],
    }


@app.post("/submit", response_model=SubmitResponse)
def submit(req: SubmitRequest) -> SubmitResponse:
    names = [s.name for s in req.schemes]
    if len(set(names)) != len(names):
        raise HTTPException(400, "scheme names must be unique")
    if not (0 <= req.seed <= 2**31 - 1):
        raise HTTPException(400, "seed out of range")

    base_grad, base_loss, base_peak = baseline_gradient(req.seed)
    results = []
    for scheme in req.schemes:
        r = run_scheme(req.seed, req.budget_bytes, scheme.retained_ops, base_grad)
        r["name"] = scheme.name
        results.append(ResultOut(**r))

    return SubmitResponse(
        budget_bytes=req.budget_bytes,
        seed=req.seed,
        baseline=BaselineOut(
            seed=req.seed,
            peak_bytes=int(base_peak),
            loss=float(base_loss),
            gradient_l2_norm=float(np.linalg.norm(base_grad)),
            retained_ops=list(range(-1, N_OPS)),
            stored_mask_digests={},
        ),
        results=results,
    )
