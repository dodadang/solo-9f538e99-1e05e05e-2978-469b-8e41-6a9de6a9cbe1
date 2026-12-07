"""FastAPI app: submit retention schemes, get measured peak / replay results.

Two submission modes share one endpoint:

* No ``deadline_ms`` -> the original contract: the baseline and every scheme
  run to completion in submission order and a :class:`SubmitResponse` is
  returned.
* With ``deadline_ms`` -> a shared wall-clock cutoff (counted from request
  acceptance) bounds the whole order.  The baseline runs first, then the
  schemes in order inside a worker thread; the endpoint waits only until the
  cutoff and returns a :class:`TimedSubmitResponse` with whatever finished.
  Unfinished slots are reported as ``status="timeout"`` in submission order.
  The worker stops at the next operator boundary after the cutoff and any
  result it produces late is discarded.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator, model_validator

from .data import CLASS_NAMES, N_BATCH, N_CLASSES, N_FEATURES, X_BATCH, Y_BATCH
from .deadline import Deadline, DeadlineExpired
from .model import DROPOUT_P, LAYER_WIDTHS, N_OPS, OP_KINDS, RESIDUAL_OPS
from .runner import (
    LOGITS_OP,
    act_bytes,
    baseline_gradient,
    plan_bookkeeping,
    run_scheme,
)

DEFAULT_BUDGET = 95_000
DEFAULT_SEED = 20261206

logger = logging.getLogger("app.main")

app = FastAPI(
    title="Vibration QC Activation-Retention Lab",
    version="1.1.0",
    description=(
        "Submit activation-retention (checkpointing) schemes for a small "
        "residual+dropout vibration classifier.  Each scheme is run on the "
        "same weights and seed as a full-retention baseline; the API reports "
        "peak resident bytes (activations + masks, including recompute "
        "temporaries), extra forward layer calls and the maximum gradient "
        "difference vs the baseline.  Schemes that would exceed the shared "
        "byte budget stop at the offending allocation and report the reason; "
        "the remaining schemes still run.  "
        "Optional ``deadline_ms`` imposes one shared millisecond cutoff from "
        "request acceptance: the baseline is computed first and schemes follow "
        "in submission order; everything finished before the cutoff is reported "
        "normally (including byte-budget stops), while the baseline and any "
        "unfinished schemes are marked ``timeout`` in order and the packet is "
        "returned at the cutoff even if an operator is still running."
    ),
)


@app.middleware("http")
async def stamp_acceptance(request: Request, call_next):
    """Record the earliest monotonic timestamp for every request.

    The /submit deadline is anchored here so that parsing / validation happen
    after the acceptance clock starts, matching "counted from acceptance".
    """
    request.state.accepted_perf = time.perf_counter()
    return await call_next(request)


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
    deadline_ms: int | None = Field(
        default=None, ge=1,
        description=(
            "Optional shared wall-clock deadline in milliseconds, counted from "
            "request acceptance. The full-retention baseline runs first, then "
            "schemes run in submission order against the same cutoff. Schemes "
            "finishing before the cutoff are returned normally (including "
            "budget_exceeded); unfinished schemes are returned as "
            "status='timeout' in submission order and the response is sent at "
            "the deadline even while the current operator is still executing. "
            "Omit the field to use the original run-to-completion contract."
        ),
        json_schema_extra={"example": 250},
    )
    timeout_ms: int | None = Field(
        default=None, ge=1,
        description="Deprecated alias for deadline_ms; accepted for compatibility.",
    )
    schemes: list[Scheme] = Field(..., min_length=1, max_length=64)

    @model_validator(mode="after")
    def _merge_deadline_alias(self) -> SubmitRequest:
        if self.timeout_ms is not None:
            if self.deadline_ms is not None and self.deadline_ms != self.timeout_ms:
                raise ValueError("deadline_ms and timeout_ms must agree when both are provided")
            self.deadline_ms = self.timeout_ms
        return self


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
    """Original, unbounded response contract (returned when no deadline is given)."""

    budget_bytes: int
    seed: int
    baseline: BaselineOut
    results: list[ResultOut]


class SchemeDeadlineState(BaseModel):
    index: int
    name: str
    status: str
    completed_before_deadline: bool
    elapsed_ms: float | None = None
    stage: str | None = None
    op_index: int | None = None


class DeadlineReport(BaseModel):
    deadline_ms: int
    response_elapsed_ms: float
    deadline_hit: bool
    baseline_status: str = Field(description="'completed' or 'timeout'")
    baseline_elapsed_ms: float | None = None
    baseline_failure: dict[str, Any] | None = Field(
        default=None,
        description="Interruption detail (phase/op/elapsed) when the baseline timed out.",
    )
    schemes_total: int
    schemes_completed: int
    schemes_timed_out: int
    scheme_states: list[SchemeDeadlineState]
    message: str


class TimedSubmitResponse(BaseModel):
    """Response for a deadline-bounded submission.

    ``baseline`` is null when the full-retention baseline did not finish before
    the shared cutoff; ``baseline_status`` states this explicitly.  ``results``
    always has one entry per submitted scheme in submission order; unfinished
    slots use ``status="timeout"`` with a ``failure.reason="deadline_timeout"``
    detail object.
    """

    budget_bytes: int
    seed: int
    deadline_ms: int
    timeout_ms: int | None = Field(default=None, description="Echo of the deprecated alias, if used.")
    baseline_status: str
    baseline: BaselineOut | None
    deadline: DeadlineReport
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


# ---------------------------------------------------------------------------
# Deadline-bounded orchestration
# ---------------------------------------------------------------------------
class _Slot:
    """Mutable per-scheme slot shared between the worker and the response builder."""

    __slots__ = (
        "_lock",
        "finished_at",
        "index",
        "result",
        "scheme",
        "started_at",
        "timeout_detail",
    )

    def __init__(self, index: int, scheme: Scheme) -> None:
        self.index = index
        self.scheme = scheme
        self._lock = threading.Lock()
        self.result: dict[str, Any] | None = None
        self.finished_at: float | None = None
        self.started_at: float | None = None
        self.timeout_detail: dict[str, Any] | None = None

    def publish(self, result: dict[str, Any], finished_at: float) -> None:
        with self._lock:
            self.result = result
            self.finished_at = finished_at

    def mark_timeout(self, detail: dict[str, Any]) -> None:
        with self._lock:
            self.timeout_detail = detail

    def snapshot(self) -> tuple[dict[str, Any] | None, float | None, dict[str, Any] | None]:
        with self._lock:
            return self.result, self.finished_at, self.timeout_detail


class _OrderState:
    def __init__(self, req: SubmitRequest) -> None:
        self.req = req
        self.done = threading.Event()
        self.slots = [_Slot(i, scheme) for i, scheme in enumerate(req.schemes)]
        self._lock = threading.Lock()
        self.baseline: BaselineOut | None = None
        self.baseline_grad: np.ndarray | None = None
        self.baseline_finished_at: float | None = None
        self.baseline_elapsed_ms: float | None = None
        self.baseline_timeout: dict[str, Any] | None = None
        self.fatal: str | None = None

    def publish_baseline(self, out: BaselineOut, grad: np.ndarray,
                         finished_at: float, elapsed_ms: float) -> None:
        with self._lock:
            self.baseline = out
            self.baseline_grad = grad
            self.baseline_finished_at = finished_at
            self.baseline_elapsed_ms = elapsed_ms

    def snapshot_baseline(self) -> tuple[BaselineOut | None, float | None,
                                         float | None, dict[str, Any] | None]:
        with self._lock:
            return (self.baseline, self.baseline_finished_at,
                    self.baseline_elapsed_ms, self.baseline_timeout)

    def mark_baseline_timeout(self, detail: dict[str, Any], elapsed_ms: float) -> None:
        with self._lock:
            self.baseline_timeout = detail
            self.baseline_elapsed_ms = elapsed_ms


def _timeout_detail(deadline: Deadline, stage: str | None, op_index: int | None,
                    elapsed_ms: float, *, not_started: bool,
                    message: str | None = None) -> dict[str, Any]:
    return {
        "reason": "deadline_timeout",
        "message": message or (
            f"the shared {deadline.timeout_ms} ms order deadline was reached "
            f"during {stage or 'the order'} (op {op_index}); this scheme did "
            f"not finish before the response was returned and is marked timeout"
        ),
        "phase": stage,
        "op_index": op_index,
        "deadline_ms": deadline.timeout_ms,
        "elapsed_ms": round(float(elapsed_ms), 3),
        "not_started": bool(not_started),
    }


def _order_worker(req: SubmitRequest, deadline: Deadline, state: _OrderState) -> None:
    """Run baseline then schemes in order; never raise into the thread pool."""
    try:
        # Stage 1: the full-retention baseline always goes first.
        try:
            base_grad, base_loss, base_peak = baseline_gradient(req.seed, deadline=deadline)
        except DeadlineExpired as exc:
            detail = _timeout_detail(
                deadline, exc.stage, exc.op_index, exc.elapsed_ms, not_started=False,
                message=(f"the {deadline.timeout_ms} ms shared deadline expired before "
                         f"the full-retention baseline finished ({exc.stage}, op "
                         f"{exc.op_index} at {exc.elapsed_ms:.1f} ms); the baseline is "
                         f"reported as timeout and all {len(state.slots)} scheme(s) are "
                         f"marked timeout in submission order"),
            )
            state.mark_baseline_timeout(detail, exc.elapsed_ms)
            for slot in state.slots:
                slot.mark_timeout(_timeout_detail(
                    deadline, "baseline", None, deadline.elapsed_ms(), not_started=True,
                    message="not started: the full-retention baseline did not finish before the shared deadline"))
            return

        finished_at = time.perf_counter()
        base_out = BaselineOut(
            seed=req.seed,
            peak_bytes=int(base_peak),
            loss=float(base_loss),
            gradient_l2_norm=float(np.linalg.norm(base_grad)),
            retained_ops=list(range(-1, N_OPS)),
            stored_mask_digests={},
        )
        state.publish_baseline(
            base_out, base_grad, finished_at,
            (finished_at - deadline.start) * 1000.0,
        )

        # Stage 2: schemes in exact submission order, sharing the deadline.
        for slot in state.slots:
            if deadline.expired():
                slot.mark_timeout(_timeout_detail(
                    deadline, deadline.last_stage or "before_scheme", deadline.last_op,
                    deadline.elapsed_ms(), not_started=True))
                for later in state.slots[slot.index + 1:]:
                    later.mark_timeout(_timeout_detail(
                        deadline, "not_started", None, deadline.elapsed_ms(),
                        not_started=True,
                        message="not started: the shared deadline was already exhausted by an earlier scheme"))
                return

            slot.started_at = time.perf_counter()
            result = run_scheme(
                req.seed, req.budget_bytes, slot.scheme.retained_ops,
                state.baseline_grad,  # type: ignore[arg-type]
                deadline=deadline,
            )
            result["name"] = slot.scheme.name
            finished_at = time.perf_counter()
            slot.publish(result, finished_at)

            if result.get("status") == "timeout":
                # The simulator stopped this scheme at a boundary after the
                # cutoff.  The HTTP builder may already have answered; either
                # way every later slot stays a timeout in submission order and
                # the late result is not part of the cutoff packet.
                for later in state.slots[slot.index + 1:]:
                    later.mark_timeout(_timeout_detail(
                        deadline, "not_started", None, deadline.elapsed_ms(),
                        not_started=True,
                        message="not started: the shared deadline was exhausted while an earlier scheme was running"))
                return
    except Exception as exc:  # pragma: no cover - defensive boundary
        logger.exception("deadline submit order failed")
        # A single string attribute publish; the endpoint reads it after the
        # done event is set.
        state.fatal = f"{type(exc).__name__}: {exc}"
    finally:
        state.done.set()


def _timeout_result_out(scheme: Scheme, budget_bytes: int,
                        failure: dict[str, Any]) -> ResultOut:
    requested, effective, implicit, retained_bytes = plan_bookkeeping(scheme.retained_ops)
    failure = dict(failure)
    failure.setdefault("reason", "deadline_timeout")
    return ResultOut(
        name=scheme.name,
        status="timeout",
        retained_ops=requested,
        effective_retained_ops=effective,
        implicit_residual_retained_ops=implicit,
        retained_bytes=retained_bytes,
        # The interrupted run's partial peak is only known inside the worker;
        # the cutoff packet deliberately does not wait for it.  Accounting for
        # a timeout slot is therefore not claimed; the failure detail carries
        # the interruption stage.
        peak_bytes=0,
        budget_bytes=int(budget_bytes),
        within_budget=False,
        extra_forward_layer_calls=0,
        mask_replay={"layers_checked": [], "digests_match_first_pass": None,
                     "first_pass_digests": {}},
        gradient_check=None,
        loss=None,
        gradient_l2_norm=None,
        failure=failure,
    )


def _slot_timeout_failure(slot: _Slot, deadline: Deadline,
                          result_dict: dict[str, Any] | None,
                          timeout_detail: dict[str, Any] | None,
                          response_elapsed_ms: float) -> dict[str, Any]:
    """Build the authoritative cutoff-view failure detail for one slot."""
    if timeout_detail is not None:
        return timeout_detail
    if result_dict is not None and isinstance(result_dict.get("failure"), dict):
        # The worker produced an interruption result, but it arrived at/after
        # the cutoff and is therefore discarded as a packet result; its detail
        # still describes the same interruption accurately.
        return result_dict["failure"]
    if slot.started_at is None:
        # This scheme never started: the shared cutoff was exhausted by the
        # baseline or an earlier scheme.  Record what was in flight when the
        # packet was due as the blocking context.
        return _timeout_detail(
            deadline, "not_started", None, response_elapsed_ms, not_started=True,
            message=(f"scheme {slot.scheme.name!r} never started: the shared "
                     f"{deadline.timeout_ms} ms deadline was exhausted by the baseline "
                     f"or an earlier scheme (in-flight boundary at response time: "
                     f"{deadline.last_stage} op {deadline.last_op})"),
        )
    # The scheme was running when the deadline packet was assembled.
    return _timeout_detail(
        deadline, deadline.last_stage, deadline.last_op, response_elapsed_ms,
        not_started=False,
        message=(f"the shared {deadline.timeout_ms} ms deadline was reached while "
                 f"scheme {slot.scheme.name!r} was executing {deadline.last_stage} "
                 f"at op {deadline.last_op}; the packet is returned now and the "
                 f"operator is allowed to finish its boundary wrap-up before the "
                 f"order stops"),
    )


def _build_timed_response(req: SubmitRequest, deadline: Deadline,
                         state: _OrderState) -> TimedSubmitResponse:
    now = time.perf_counter()
    response_elapsed_ms = deadline.elapsed_ms(now)
    cutoff = deadline.deadline_at

    baseline_out, base_finished_at, base_elapsed_ms, base_timeout = state.snapshot_baseline()
    baseline_failure_detail: dict[str, Any] | None = None
    if baseline_out is not None and base_finished_at is not None and base_finished_at <= cutoff:
        baseline_status = "completed"
        baseline_response: BaselineOut | None = baseline_out
        baseline_report_ms = base_elapsed_ms
    else:
        baseline_status = "timeout"
        baseline_response = None
        if base_timeout is not None:
            # The worker observed the expiry and published its detail; this can
            # only happen if the packet assembly raced the worker, in which case
            # the detail is still the accurate baseline interruption record.
            baseline_report_ms = base_timeout.get("elapsed_ms")
            baseline_failure_detail = base_timeout
        else:
            # Cutoff packet is assembled while the baseline operator is still
            # in flight; describe the boundary the worker last reached.
            baseline_report_ms = response_elapsed_ms
            baseline_failure_detail = _timeout_detail(
                deadline, deadline.last_stage or "baseline", deadline.last_op,
                response_elapsed_ms, not_started=False,
                message=(f"the {deadline.timeout_ms} ms shared deadline was reached "
                         f"while the full-retention baseline was executing "
                         f"{deadline.last_stage} at op {deadline.last_op}; the "
                         f"baseline is explicitly reported as timeout"),
            )

    results: list[ResultOut] = []
    states: list[SchemeDeadlineState] = []
    completed_count = 0
    timed_out_count = 0

    for slot in state.slots:
        result_dict, finished_at, timeout_detail = slot.snapshot()
        finished_before = (
            result_dict is not None
            and finished_at is not None
            and finished_at <= cutoff
            and result_dict.get("status") != "timeout"
        )
        if finished_before:
            out = ResultOut(**result_dict)
            results.append(out)
            completed_count += 1
            states.append(SchemeDeadlineState(
                index=slot.index, name=slot.scheme.name, status=out.status,
                completed_before_deadline=True,
                elapsed_ms=round((finished_at - deadline.start) * 1000.0, 3),
            ))
            continue

        # Not finished before the cutoff (or its result arrived late and is
        # discarded): emit the ordered timeout slot.
        failure_detail = _slot_timeout_failure(
            slot, deadline, result_dict, timeout_detail, response_elapsed_ms,
        )
        out = _timeout_result_out(slot.scheme, req.budget_bytes, failure_detail)
        results.append(out)
        timed_out_count += 1
        failure = out.failure or {}
        states.append(SchemeDeadlineState(
            index=slot.index, name=slot.scheme.name, status="timeout",
            completed_before_deadline=False,
            elapsed_ms=failure.get("elapsed_ms") if isinstance(failure.get("elapsed_ms"), (int, float)) else None,
            stage=failure.get("phase") if isinstance(failure.get("phase"), str) else None,
            op_index=failure.get("op_index") if isinstance(failure.get("op_index"), int) else None,
        ))

    deadline_hit = now >= cutoff
    total = len(state.slots)
    if baseline_status == "timeout":
        message = (
            f"Deadline {deadline.timeout_ms} ms was reached before the full-retention "
            f"baseline finished; the baseline is explicitly reported as timeout and all "
            f"{total} scheme(s) are marked timeout in submission order"
            + (f"; {completed_count} scheme result(s) had already completed" if completed_count else "")
            + ". Late work from the in-flight operator is stopped and discarded."
        )
    elif timed_out_count == 0:
        message = (
            f"Baseline and all {total} scheme(s) completed within the shared "
            f"{deadline.timeout_ms} ms deadline (response assembled at "
            f"{response_elapsed_ms:.1f} ms); every outcome is reported normally, "
            f"including byte-budget stops."
        )
    else:
        message = (
            f"Deadline {deadline.timeout_ms} ms reached at {response_elapsed_ms:.1f} ms "
            f"(baseline finished in {baseline_report_ms:.1f} ms); {completed_count} of "
            f"{total} scheme(s) finished before the cutoff and are reported normally "
            f"(including byte-exceeded schemes); {timed_out_count} unfinished scheme(s) "
            f"are marked timeout in submission order. The in-flight operator may finish "
            f"its boundary wrap-up, after which this order stops and late results are discarded."
        )

    report = DeadlineReport(
        deadline_ms=deadline.timeout_ms,
        response_elapsed_ms=round(response_elapsed_ms, 3),
        deadline_hit=deadline_hit,
        baseline_status=baseline_status,
        baseline_elapsed_ms=(round(float(baseline_report_ms), 3)
                             if isinstance(baseline_report_ms, (int, float)) else None),
        baseline_failure=baseline_failure_detail,
        schemes_total=total,
        schemes_completed=completed_count,
        schemes_timed_out=timed_out_count,
        scheme_states=states,
        message=message,
    )
    return TimedSubmitResponse(
        budget_bytes=req.budget_bytes,
        seed=req.seed,
        deadline_ms=req.deadline_ms,  # type: ignore[arg-type]
        timeout_ms=req.timeout_ms,
        baseline_status=baseline_status,
        baseline=baseline_response,
        deadline=report,
        results=results,
    )


def _submit_legacy(req: SubmitRequest) -> SubmitResponse:
    """Original synchronous path: run baseline + every scheme to completion."""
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


@app.post("/submit")
def submit(req: SubmitRequest, request: Request) -> SubmitResponse | TimedSubmitResponse:
    names = [s.name for s in req.schemes]
    if len(set(names)) != len(names):
        raise HTTPException(400, "scheme names must be unique")
    if not (0 <= req.seed <= 2**31 - 1):
        raise HTTPException(400, "seed out of range")

    if req.deadline_ms is None:
        # No millisecond limit: preserve the original interface contract exactly.
        return _submit_legacy(req)

    accepted_at = getattr(request.state, "accepted_perf", None)
    deadline = Deadline.create(req.deadline_ms, start=accepted_at)
    state = _OrderState(req)
    worker = threading.Thread(
        target=_order_worker,
        args=(req, deadline, state),
        name=f"submit-order-seed-{req.seed}",
        daemon=True,
    )
    worker.start()
    # Wait only until the order completes or the shared cutoff.  We deliberately
    # do not join the worker here: the packet is due at the deadline even if an
    # operator is still executing.  (Event.wait takes seconds; the deadline
    # helper reports milliseconds.)
    state.done.wait(timeout=max(0.0, deadline.remaining_ms() / 1000.0))
    if state.fatal is not None:
        # Unexpected worker failure (expected budget/deadline stops are encoded
        # as results, not raised).  Nothing usable was produced.
        logger.error("deadline submit order failed: %s", state.fatal)
        raise HTTPException(status_code=500, detail="the submission run failed unexpectedly")
    return _build_timed_response(req, deadline, state)
