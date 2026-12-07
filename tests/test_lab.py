"""Self-tests for recompuation fidelity, mask replay and budget enforcement."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.data import FEATURE_DIM, N_BATCH, N_CLASSES
from app.main import app
from app.model import LAYER_WIDTHS, N_OPS
from app.runner import (
    GRAD_BYTES, baseline_gradient, act_bytes, dropout_mask, mask_digest,
    mask_bytes, run_scheme,
)

SEED = 20261206
BIG = 10**9
BASE_GRAD, BASE_LOSS, BASE_PEAK = baseline_gradient(SEED)


@pytest.fixture(scope="module")
def base():
    return baseline_gradient(SEED)


def test_baseline_is_deterministic():
    g1, l1, p1 = baseline_gradient(SEED)
    g2, l2, p2 = baseline_gradient(SEED)
    assert np.array_equal(g1, g2)
    assert l1 == l2 and p1 == p2
    assert np.isfinite(g1).all()


def test_baseline_seed_sensitivity():
    other, _, _ = baseline_gradient(SEED + 1)
    assert not np.allclose(other, BASE_GRAD)


def test_full_retention_matches_baseline_exactly():
    r = run_scheme(SEED, BIG, list(range(N_OPS)), BASE_GRAD)
    assert r["status"] == "ok"
    assert r["extra_forward_layer_calls"] == 0
    assert r["gradient_check"]["max_abs_diff"] == 0.0
    assert r["mask_replay"]["digests_match_first_pass"] is True


@pytest.mark.parametrize(
    "plan",
    [
        [],
        [2, 8],
        [2, 5, 8, 11],
        [5, 8],
        [2, 4, 6, 9, 12],
        [0, 3, 6, 10],
        [2, 5, 7, 12],
    ],
)
def test_every_plan_reproduces_baseline_gradient(plan):
    r = run_scheme(SEED, BIG, plan, BASE_GRAD)
    assert r["status"] == "ok", r["failure"]
    assert r["gradient_check"]["allclose"] is True
    assert r["gradient_check"]["max_abs_diff"] <= 1e-12
    assert r["mask_replay"]["digests_match_first_pass"] is True


def test_mask_replay_uses_same_masks_as_first_pass():
    # Any regenerated mask digest must equal the first-pass digest.
    r = run_scheme(SEED, BIG, [], BASE_GRAD)
    checked = set(r["mask_replay"]["layers_checked"])
    assert checked == {2, 5, 7, 12}
    # Independently recompute the stateless masks.
    for op in (2, 5, 7, 12):
        m = dropout_mask(SEED, op, (N_BATCH, LAYER_WIDTHS[op]))
        assert mask_digest(m) == r["mask_replay"]["first_pass_digests"][str(op)]


def test_residual_source_is_retained_implicitly_and_charged():
    # No plan entry for op 2, yet op 8 reads activation 2.
    r = run_scheme(SEED, BIG, [5, 8], BASE_GRAD)
    assert r["implicit_residual_retained_ops"] == [2]
    assert 2 in r["effective_retained_ops"]
    assert r["gradient_check"]["max_abs_diff"] <= 1e-12


def test_full_retention_peak_matches_hand_accounting():
    # input + all activations + logits gradient, plus the largest single mask
    # temporary during backward.
    static = act_bytes(FEATURE_DIM) + sum(act_bytes(w) for w in LAYER_WIDTHS) + GRAD_BYTES
    biggest_mask = max(mask_bytes((N_BATCH, LAYER_WIDTHS[i])) for i in (2, 5, 7, 12))
    r = run_scheme(SEED, BIG, list(range(N_OPS)), BASE_GRAD)
    assert r["peak_bytes"] == static + biggest_mask
    assert r["retained_bytes"] == static - GRAD_BYTES


def test_scheme_peak_matches_hand_accounting():
    # sqrt-4 plan: effective retained = {-1,2,5,8,11,13}, segments 5->8, 8->11,
    # 2->5, -1->2 and 11->13.
    # Static kept = input + acts 2,5,8,11,13 + logits grad.
    # The largest live footprint is segment (5 -> 8): recompute acts 6 and 7
    # (op 8 is a checkpoint, so it is not recomputed) and regenerate mask 7 for
    # the backward of op 7.  peak = static + 2 act buffers + mask 7.
    static = (act_bytes(FEATURE_DIM) + sum(act_bytes(LAYER_WIDTHS[k]) for k in (2, 5, 8, 11, 13))
              + GRAD_BYTES)
    seg = 2 * act_bytes(32) + mask_bytes((N_BATCH, 32))
    r = run_scheme(SEED, BIG, [2, 5, 8, 11], BASE_GRAD)
    assert r["peak_bytes"] == static + seg == 67392
    # 12 must be recomputed under the 13 checkpoint; 9,10 under 8; 6,7 under 5;
    # 3,4 under 2; 0,1 under the input = 9 layer calls in total.
    assert r["extra_forward_layer_calls"] == 9


def test_budget_cutoff_is_exact():
    r = run_scheme(SEED, BIG, [2, 5, 8, 11], BASE_GRAD)
    peak = r["peak_bytes"]
    at_limit = run_scheme(SEED, peak, [2, 5, 8, 11], BASE_GRAD)
    just_under = run_scheme(SEED, peak - 1, [2, 5, 8, 11], BASE_GRAD)
    assert at_limit["status"] == "ok"
    assert just_under["status"] == "budget_exceeded"
    assert just_under["failure"]["attempted_bytes"] == peak
    assert just_under["failure"]["over_by_bytes"] == 1


def test_over_budget_scheme_stops_and_others_run():
    budget = 95_000
    results = {
        name: run_scheme(SEED, budget, plan, BASE_GRAD)
        for name, plan in [
            ("full", list(range(N_OPS)),
             ),
            ("seg8", [2, 8]),
            ("sqrt4", [2, 5, 8, 11]),
            ("root", []),
        ]
    }
    assert results["full"]["status"] == "budget_exceeded"
    assert results["root"]["status"] == "budget_exceeded"
    assert results["seg8"]["status"] == "ok"
    assert results["sqrt4"]["status"] == "ok"
    for stopped in ("full", "root"):
        f = results[stopped]["failure"]
        assert f["reason"] == "budget_exceeded"
        assert f["attempted_bytes"] > f["budget_bytes"]
        assert f["phase"] in ("first_forward", "backward")
        assert results[stopped]["gradient_check"] is None
        assert results[stopped]["peak_bytes"] <= f["attempted_bytes"]


def test_budget_failure_reports_phase():
    r = run_scheme(SEED, 30_000, [], BASE_GRAD)
    assert r["status"] == "budget_exceeded"
    assert r["failure"]["phase"] == "first_forward"


def test_invalid_retained_op_reported():
    r = run_scheme(SEED, BIG, [99], BASE_GRAD)
    assert r["status"] == "invalid"
    assert r["failure"]["reason"] == "invalid_retained_op"


def test_dropout_masks_are_stateless_across_runs():
    a = dropout_mask(SEED, 7, (N_BATCH, 32))
    b = dropout_mask(SEED, 7, (N_BATCH, 32))
    c = dropout_mask(SEED + 1, 7, (N_BATCH, 32))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_negative_values_are_retained_through_replay():
    # The replay must preserve signed activations (ReLU caches need them),
    # not only non-negative post-ReLU values.
    r = run_scheme(SEED, BIG, [2, 8], BASE_GRAD)
    assert r["gradient_check"]["max_abs_diff"] == 0.0


# ------------------------------- API tests --------------------------------
client = TestClient(app)


def test_api_health_and_topology():
    assert client.get("/healthz").json() == {"status": "ok"}
    t = client.get("/topology").json()
    assert t["n_ops"] == N_OPS and t["n_batch"] == N_BATCH
    assert any(op.get("residual_source_op") == 2 for op in t["ops"])


def test_api_samples():
    s = client.get("/samples").json()
    assert len(s["preview"]) == len(s["labels"]) == 5
    assert len(s["preview"][0]) == FEATURE_DIM


def test_api_submit_mixed_outcomes():
    body = {
        "budget_bytes": 95_000,
        "seed": SEED,
        "schemes": [
            {"name": "full", "retained_ops": list(range(N_OPS))},
            {"name": "seg8", "retained_ops": [2, 8]},
            {"name": "sqrt4", "retained_ops": [2, 5, 8, 11]},
            {"name": "root", "retained_ops": []},
        ],
    }
    r = client.post("/submit", json=body)
    assert r.status_code == 200
    payload = r.json()
    by_name = {x["name"]: x for x in payload["results"]}
    assert by_name["seg8"]["status"] == "ok"
    assert by_name["sqrt4"]["status"] == "ok"
    assert by_name["full"]["status"] == "budget_exceeded"
    assert by_name["root"]["status"] == "budget_exceeded"
    assert by_name["sqrt4"]["gradient_check"]["allclose"] is True
    assert payload["baseline"]["peak_bytes"] == BASE_PEAK


def test_api_default_budget_and_seed():
    r = client.post("/submit", json={"schemes": [{"name": "x", "retained_ops": [2, 8]}]}).json()
    assert r["budget_bytes"] == 95_000 and r["seed"] == SEED


def test_api_rejects_bad_requests():
    assert client.post("/submit", json={"schemes": []}).status_code == 422
    assert client.post("/submit", json={
        "schemes": [{"name": "a", "retained_ops": [99]}]}).status_code == 422
    assert client.post("/submit", json={
        "schemes": [{"name": "a", "retained_ops": [1]},
                    {"name": "a", "retained_ops": [2]}]}).status_code == 400
    assert client.post("/submit", json={"budget_bytes": 0,
                     "schemes": [{"name": "a", "retained_ops": []}]}).status_code == 422


def test_api_reproducible_across_calls():
    body = {"budget_bytes": 95_000, "seed": SEED,
            "schemes": [{"name": "p", "retained_ops": [2, 8]}]}
    a = client.post("/submit", json=body).json()["results"][0]
    b = client.post("/submit", json=body).json()["results"][0]
    assert a["peak_bytes"] == b["peak_bytes"]
    assert a["extra_forward_layer_calls"] == b["extra_forward_layer_calls"]
    assert a["gradient_check"]["max_abs_diff"] == b["gradient_check"]["max_abs_diff"]
    assert a["mask_replay"]["first_pass_digests"] == b["mask_replay"]["first_pass_digests"]


def test_all_small_retention_subsets_reproduce_baseline_exhaustively():
    """Every subset of up to 8 retained ops must match the baseline exactly."""
    import itertools
    import math

    checked = 0
    for k in range(0, 9):
        for combo in itertools.combinations(range(N_OPS), k):
            r = run_scheme(SEED, 10**12, list(combo), BASE_GRAD)
            assert r["status"] == "ok", (combo, r["failure"])
            assert r["gradient_check"]["max_abs_diff"] <= 1e-12, combo
            assert r["mask_replay"]["digests_match_first_pass"] is True, combo
            checked += 1
    assert checked == sum(math.comb(N_OPS, k) for k in range(9)) == 12911


def test_stopped_scheme_reports_masks_verified_before_cutoff():
    # root-only stops during backward, after some masks have been regenerated.
    r = run_scheme(SEED, 95_000, [], BASE_GRAD)
    assert r["status"] == "budget_exceeded"
    mr = r["mask_replay"]
    assert mr["layers_checked"] == [5, 7]
    assert mr["digests_match_first_pass"] is True
    # full-retain stops in the first forward, before any mask is regenerated.
    r2 = run_scheme(SEED, 95_000, list(range(N_OPS)), BASE_GRAD)
    assert r2["mask_replay"]["layers_checked"] == []
    assert r2["mask_replay"]["digests_match_first_pass"] is None
