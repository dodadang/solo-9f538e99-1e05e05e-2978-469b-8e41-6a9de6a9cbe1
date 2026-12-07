"""Tests for the optional millisecond deadline on ``POST /submit``.

The real NumPy operators run in well under a millisecond, so deterministic
cut-off tests install ``app.runner.op_boundary_hook`` latency injections.  The
hook runs inside the order's worker thread at operator boundaries and lets a
specific operator block past the deadline, exercising the exact
"answer at the cutoff while the current operator is still running; let it
wrap up, then stop and discard late results" contract.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app import runner
from app.deadline import Deadline, DeadlineExpired
from app.main import app
from app.runner import baseline_gradient, run_scheme

SEED = 20261206
BIG = 10**9
BASE_GRAD, _, BASE_PEAK = baseline_gradient(SEED)

client = TestClient(app)

MIXED_SCHEMES = [
    {"name": "full", "retained_ops": list(range(14))},
    {"name": "seg8", "retained_ops": [2, 8]},
    {"name": "sqrt4", "retained_ops": [2, 5, 8, 11]},
    {"name": "root", "retained_ops": []},
]


class HookRecorder:
    """Thread-safe (op, stage) call log with optional blocking rules."""

    def __init__(self, block=None):
        self.calls: list[tuple[int, str]] = []
        self._lock = threading.Lock()
        self._block = block

    def __call__(self, op: int, stage: str) -> None:
        with self._lock:
            self.calls.append((op, stage))
        if self._block is not None:
            self._block(op, stage)

    def stages(self) -> set[str]:
        with self._lock:
            return {stage for _, stage in self.calls}

    def count(self, op: int, stage: str) -> int:
        with self._lock:
            return sum(1 for o, s in self.calls if o == op and s == stage)

    def last(self) -> tuple[int, str] | None:
        with self._lock:
            return self.calls[-1] if self.calls else None


def _post_deadline(deadline_ms, schemes=None, **extra):
    body = {
        "budget_bytes": 95_000,
        "seed": SEED,
        "deadline_ms": deadline_ms,
        "schemes": MIXED_SCHEMES if schemes is None else schemes,
    }
    body.update(extra)
    return client.post("/submit", json=body)


# ---------------------------------------------------------------------------
# Contract compatibility
# ---------------------------------------------------------------------------
def test_no_deadline_returns_original_contract_shape():
    r = client.post("/submit", json={
        "budget_bytes": 95_000, "seed": SEED,
        "schemes": [{"name": "sqrt4", "retained_ops": [2, 5, 8, 11]}]})
    assert r.status_code == 200
    payload = r.json()
    # The unbounded path is byte-for-byte the original response model: no
    # deadline fields are added and the baseline is always present.
    assert set(payload.keys()) == {"budget_bytes", "seed", "baseline", "results"}
    assert payload["baseline"]["peak_bytes"] == BASE_PEAK
    assert payload["results"][0]["status"] == "ok"
    assert payload["results"][0]["gradient_check"]["allclose"] is True
    # Nullable outcome fields keep their explicit nulls (original wire shape).
    assert payload["results"][0]["failure"] is None


def test_deadline_zero_and_negative_rejected():
    assert _post_deadline(0, schemes=[{"name": "a", "retained_ops": []}]).status_code == 422
    assert _post_deadline(-5, schemes=[{"name": "a", "retained_ops": []}]).status_code == 422
    assert client.post("/submit", json={
        "deadline_ms": "soon", "schemes": [{"name": "a", "retained_ops": []}]}
    ).status_code == 422


def test_timeout_ms_alias_is_accepted_and_echoed():
    r = client.post("/submit", json={
        "seed": SEED, "timeout_ms": 3000,
        "schemes": [{"name": "seg8", "retained_ops": [2, 8]}]})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["deadline_ms"] == 3000
    assert p["timeout_ms"] == 3000
    assert p["deadline"]["deadline_ms"] == 3000
    assert p["deadline"]["deadline_hit"] is False
    assert p["baseline_status"] == "completed"


def test_deadline_and_alias_conflict_rejected():
    r = client.post("/submit", json={
        "deadline_ms": 1000, "timeout_ms": 2000,
        "schemes": [{"name": "a", "retained_ops": []}]})
    assert r.status_code == 422


def test_openapi_and_docs_expose_deadline():
    docs = client.get("/docs")
    assert docs.status_code == 200 and "swagger" in docs.text.lower()
    spec = client.get("/openapi.json").json()
    props = spec["components"]["schemas"]["SubmitRequest"]["properties"]
    assert "deadline_ms" in props
    deadline_schema = props["deadline_ms"]
    integer_branch = next(b for b in deadline_schema["anyOf"] if b.get("type") == "integer")
    assert integer_branch["minimum"] == 1
    assert "maximum" not in integer_branch  # any positive millisecond value is accepted
    assert {"type": "null"} in deadline_schema["anyOf"]
    assert "timeout_ms" in props
    # The 200 response documents both the legacy and deadline response models.
    response_schema = spec["paths"]["/submit"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
    refs = {b.get("$ref", "").split("/")[-1] for b in response_schema["anyOf"]}
    assert refs == {"SubmitResponse", "TimedSubmitResponse"}


# ---------------------------------------------------------------------------
# Scenario 1: everything finishes on time
# ---------------------------------------------------------------------------
def test_deadline_on_time_reports_all_outcomes_including_budget_stops():
    t0 = time.perf_counter()
    r = _post_deadline(5_000)
    wall_ms = (time.perf_counter() - t0) * 1000
    assert r.status_code == 200
    p = r.json()

    report = p["deadline"]
    assert report["deadline_ms"] == 5_000
    assert report["deadline_hit"] is False
    assert report["baseline_status"] == "completed"
    assert p["baseline"] is not None and p["baseline"]["peak_bytes"] == BASE_PEAK
    assert report["schemes_total"] == 4
    assert report["schemes_completed"] == 4
    assert report["schemes_timed_out"] == 0
    assert report["response_elapsed_ms"] < 5_000

    by_name = {x["name"]: x for x in p["results"]}
    assert [x["name"] for x in p["results"]] == ["full", "seg8", "sqrt4", "root"]
    # Byte-exceeded schemes are normal completed outcomes before the cutoff and
    # must be reported exactly as on the unbounded path.
    assert by_name["full"]["status"] == "budget_exceeded"
    assert by_name["full"]["failure"]["reason"] == "budget_exceeded"
    assert by_name["full"]["failure"]["over_by_bytes"] > 0
    assert by_name["root"]["status"] == "budget_exceeded"
    assert by_name["seg8"]["status"] == "ok"
    assert by_name["sqrt4"]["status"] == "ok"
    assert by_name["sqrt4"]["gradient_check"]["max_abs_diff"] == 0.0
    assert all(s["completed_before_deadline"] for s in report["scheme_states"])
    assert [s["status"] for s in report["scheme_states"]] == [
        "budget_exceeded", "ok", "ok", "budget_exceeded"]
    # The deadline path adds no latency worth speaking of for the fast workload.
    assert wall_ms < 2_000


def test_deadline_on_time_matches_unbounded_results():
    body = {"budget_bytes": 95_000, "seed": SEED,
            "schemes": [{"name": "sqrt4", "retained_ops": [2, 5, 8, 11]}]}
    legacy = client.post("/submit", json=body).json()["results"][0]
    timed = client.post("/submit", json={**body, "deadline_ms": 10_000}).json()["results"][0]
    for key in ("peak_bytes", "extra_forward_layer_calls", "retained_bytes",
                "effective_retained_ops", "mask_replay", "gradient_check"):
        assert timed[key] == legacy[key]


# ---------------------------------------------------------------------------
# Scenario 2: the baseline misses the deadline
# ---------------------------------------------------------------------------
def test_deadline_baseline_timeout_is_explicit_and_all_schemes_timeout_in_order(monkeypatch):
    recorder = HookRecorder(block=lambda op, stage: (
        time.sleep(0.25) if stage == "baseline_forward" and op == 3 else None))
    monkeypatch.setattr(runner, "op_boundary_hook", recorder)

    schemes = [
        {"name": "s1-seg8", "retained_ops": [2, 8]},
        {"name": "s2-sqrt4", "retained_ops": [2, 5, 8, 11]},
        {"name": "s3-root", "retained_ops": []},
    ]
    t0 = time.perf_counter()
    r = client.post("/submit", json={
        "deadline_ms": 80, "seed": SEED, "budget_bytes": 95_000, "schemes": schemes})
    wall_ms = (time.perf_counter() - t0) * 1000

    # The packet is due at 80 ms even though the injected baseline operator
    # blocks for 250 ms; the client must not wait for that operator.
    assert r.status_code == 200
    assert wall_ms < 200, f"response waited for the slow operator: {wall_ms:.0f} ms"

    p = r.json()
    report = p["deadline"]
    assert report["deadline_hit"] is True
    assert report["baseline_status"] == "timeout"
    assert p["baseline"] is None  # explicitly absent, not a partial baseline
    assert report["baseline_elapsed_ms"] is not None
    assert report["baseline_elapsed_ms"] <= 160  # assembled at the ~80 ms cutoff

    assert [x["name"] for x in p["results"]] == ["s1-seg8", "s2-sqrt4", "s3-root"]
    assert [x["status"] for x in p["results"]] == ["timeout", "timeout", "timeout"]
    for x in p["results"]:
        assert x["failure"]["reason"] == "deadline_timeout"
        assert x["failure"]["deadline_ms"] == 80
    assert report["schemes_completed"] == 0
    assert report["schemes_timed_out"] == 3
    assert all(s["status"] == "timeout" for s in report["scheme_states"])
    assert "baseline" in report["message"].lower() or "baseline" in report["message"]
    # The report names the baseline boundary that was in flight at the cutoff.
    bf = report["baseline_failure"]
    assert bf is not None and bf["reason"] == "deadline_timeout"
    assert bf["phase"] == "baseline_forward" and bf["op_index"] == 3

    # Let the in-flight operator wrap up and the worker hit its next boundary.
    time.sleep(0.4)
    # Only baseline boundaries ever ran: the order stopped before any scheme.
    assert recorder.stages() == {"baseline_forward"}
    assert recorder.count(13, "first_forward") == 0
    # The slow op (baseline forward op 3) was entered; expiry is observed at the
    # next boundary (op 4), whose check raises before the hook fires.
    assert recorder.last() == (3, "baseline_forward")


# ---------------------------------------------------------------------------
# Scenario 3: a scheme times out mid-run after earlier schemes finished
# ---------------------------------------------------------------------------
def test_deadline_mid_scheme_timeout_keeps_earlier_results_and_marks_rest(monkeypatch):
    # Delay the second scheme's replay recompute of op 6 (sqrt4 segment 5->8).
    # The first scheme (checkpoint at op 6) never recomputes op 6, and the
    # trailing root-only scheme must not start.
    recorder = HookRecorder(block=lambda op, stage: (
        time.sleep(0.25) if stage == "replay_recompute" and op == 6 else None))
    monkeypatch.setattr(runner, "op_boundary_hook", recorder)

    schemes = [
        {"name": "cp6-fast", "retained_ops": [6]},
        {"name": "sqrt4-slow", "retained_ops": [2, 5, 8, 11]},
        {"name": "root-tail", "retained_ops": []},
    ]
    t0 = time.perf_counter()
    r = client.post("/submit", json={
        "deadline_ms": 120, "seed": SEED, "budget_bytes": 95_000, "schemes": schemes})
    wall_ms = (time.perf_counter() - t0) * 1000

    assert r.status_code == 200
    # Cutoff is 120 ms; the injected operator sleeps 250 ms starting a few ms
    # into the order, so a correct implementation answers well before it ends.
    assert wall_ms < 220, f"response waited for the in-flight operator: {wall_ms:.0f} ms"

    p = r.json()
    report = p["deadline"]
    assert report["deadline_hit"] is True
    assert report["baseline_status"] == "completed"
    assert p["baseline"] is not None
    assert report["schemes_completed"] == 1
    assert report["schemes_timed_out"] == 2

    by_name = {x["name"]: x for x in p["results"]}
    order = [x["name"] for x in p["results"]]
    assert order == ["cp6-fast", "sqrt4-slow", "root-tail"]

    # The scheme that finished before the cutoff is reported in full.
    fast = by_name["cp6-fast"]
    assert fast["status"] == "ok"
    assert fast["gradient_check"]["allclose"] is True
    assert fast["gradient_check"]["max_abs_diff"] == 0.0

    # The in-flight scheme and every later scheme are timeout slots in order.
    slow = by_name["sqrt4-slow"]
    assert slow["status"] == "timeout"
    assert slow["failure"]["reason"] == "deadline_timeout"
    assert slow["failure"]["deadline_ms"] == 120
    assert slow["failure"]["phase"] == "replay_recompute"
    assert slow["failure"]["op_index"] == 6
    assert slow["retained_ops"] == [2, 5, 8, 11]  # plan echoed even when timed out
    assert by_name["root-tail"]["status"] == "timeout"
    assert by_name["root-tail"]["failure"]["reason"] == "deadline_timeout"

    states = {s["name"]: s for s in report["scheme_states"]}
    assert states["cp6-fast"]["completed_before_deadline"] is True
    assert states["sqrt4-slow"]["completed_before_deadline"] is False
    assert states["sqrt4-slow"]["stage"] == "replay_recompute"
    assert states["root-tail"]["completed_before_deadline"] is False

    # Let the slow operator finish and the cooperative stop propagate.
    time.sleep(0.4)
    # Exactly two first passes happened (cp6 + sqrt4); the trailing root never
    # started, and the last hook is the blocked replay op 6 itself -- the next
    # boundary (op 7) raised before its hook ran.
    assert recorder.count(13, "first_forward") == 2
    assert recorder.last() == (6, "replay_recompute")


def test_deadline_budget_exceeded_scheme_is_not_confused_with_timeout(monkeypatch):
    # A deadline long enough for the whole batch: budget stops remain status
    # budget_exceeded even though the deadline machinery is active.
    r = _post_deadline(5_000)
    p = r.json()
    statuses = {x["name"]: x["status"] for x in p["results"]}
    assert statuses == {"full": "budget_exceeded", "seg8": "ok",
                        "sqrt4": "ok", "root": "budget_exceeded"}
    assert p["deadline"]["schemes_timed_out"] == 0


# ---------------------------------------------------------------------------
# Runner / deadline unit level
# ---------------------------------------------------------------------------
def test_deadline_clock_semantics():
    d = Deadline.create(100)
    assert d.remaining_ms() <= 100
    assert d.elapsed_ms() >= 0
    assert not d.expired()
    d.check("unit", 0)  # does not raise
    past = Deadline(1, 0.0, 0.0)
    assert past.expired()
    with pytest.raises(DeadlineExpired) as ei:
        past.check("unit", 7)
    assert ei.value.stage == "unit" and ei.value.op_index == 7
    assert ei.value.deadline_ms == 1


def test_baseline_gradient_honours_deadline(monkeypatch):
    recorder = HookRecorder(block=lambda op, stage: (
        time.sleep(0.2) if stage == "baseline_forward" and op == 0 else None))
    monkeypatch.setattr(runner, "op_boundary_hook", recorder)
    with pytest.raises(DeadlineExpired):
        baseline_gradient(SEED, deadline=Deadline.create(50))


def test_run_scheme_returns_timeout_dict_when_deadline_expires(monkeypatch):
    recorder = HookRecorder(block=lambda op, stage: (
        time.sleep(0.2) if stage == "first_forward" and op == 2 else None))
    monkeypatch.setattr(runner, "op_boundary_hook", recorder)
    r = run_scheme(SEED, BIG, [2, 5, 8, 11], BASE_GRAD,
                   deadline=Deadline.create(50))
    assert r["status"] == "timeout"
    assert r["failure"]["reason"] == "deadline_timeout"
    assert r["failure"]["deadline_ms"] == 50
    assert r["failure"]["phase"] == "first_forward"
    assert r["gradient_check"] is None
    assert r["mask_replay"]["digests_match_first_pass"] is None


# ---------------------------------------------------------------------------
# Isolation under concurrent orders
# ---------------------------------------------------------------------------
def test_deadline_worker_unexpected_error_returns_500(monkeypatch):
    import app.main as main_mod

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated operator crash")

    monkeypatch.setattr(main_mod, "baseline_gradient", boom)
    r = client.post("/submit", json={
        "deadline_ms": 5_000,
        "schemes": [{"name": "a", "retained_ops": []}],
    })
    assert r.status_code == 500


def test_concurrent_deadline_orders_are_isolated():
    def one_order(_):
        c = TestClient(app)
        r = c.post("/submit", json={
            "deadline_ms": 5_000, "seed": SEED, "budget_bytes": 95_000,
            "schemes": [
                {"name": "sqrt4", "retained_ops": [2, 5, 8, 11]},
                {"name": "full", "retained_ops": list(range(14))},
            ]})
        assert r.status_code == 200
        p = r.json()
        return [(x["name"], x["status"]) for x in p["results"]], p["deadline"]["schemes_completed"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(one_order, range(8)))
    for statuses, completed in outcomes:
        assert statuses == [("sqrt4", "ok"), ("full", "budget_exceeded")]
        assert completed == 2
