# Vibration QC Activation-Retention Lab

Before fine-tuning a vibration-quality classifier, this service tests which
activation-retention (gradient-checkpointing) schemes can run the backward
pass inside a fixed byte budget. It runs each scheme on the **same weights and
the same seed** as a full-retention baseline, and reports:

* peak resident bytes (activations + dropout masks + recompute temporaries),
* extra forward layer calls during replay,
* the maximum gradient difference vs the baseline (0 at float64 in all runs here),
* or, if the scheme would exceed the budget, the phase and allocation where it
  was stopped.

A scheme that exceeds the budget is stopped at the offending allocation; every
other scheme in the same request still runs.

## Stack

FastAPI + NumPy, no external data (vibration samples are synthesised). Docker
Compose starts the API and, under a profile, the test suite.

```
app/data.py    synthesised 3-class vibration samples + FFT/statistical features
app/model.py   explicit per-op forward/backward ops; residual add + dropout
app/runner.py  retention-plan simulator, exact byte accounting, replay
app/main.py    FastAPI app (/docs, /topology, /samples, /submit)
tests/         pytest suite (replay fidelity, budget cut-off, API contract)
```

## Model

Input: 36 samples × 20 features (log-band energies of the FFT + RMS/crest/
kurtosis of a 500-sample window at 1 kHz). Classes: normal, imbalance,
looseness. The network is a small MLP with two residual skips and dropout:

| op | kind | out width | bytes (float64, batch 36) |
|---:|---|---:|---:|
| -1 | batch input | 20 | 5,760 |
| 0 | Linear 20→32 | 32 | 9,216 |
| 1 | ReLU | 32 | 9,216 |
| 2 | Dropout 0.10 | 32 | 9,216 (+9,216 mask) |
| 3 | Linear 32→32 | 32 | 9,216 |
| 4 | ReLU | 32 | 9,216 |
| 5 | Dropout 0.10 | 32 | 9,216 (+9,216 mask) |
| 6 | Linear 32→32 | 32 | 9,216 |
| 7 | Dropout 0.10 | 32 | 9,216 (+9,216 mask) |
| 8 | **Add** (reads op 2) | 32 | 9,216 |
| 9 | ReLU | 32 | 9,216 |
| 10 | Linear 32→16 | 16 | 4,608 |
| 11 | ReLU | 16 | 4,608 |
| 12 | Dropout 0.05 | 16 | 4,608 (+4,608 mask) |
| 13 | Linear 16→3 | 3 | 864 |

Cross-entropy loss; parameters are a pure function of the seed, and every
dropout mask is `mask(seed, op)`, so replay can recreate the first-pass mask
without storing it.

## API

Interactive docs at **`/docs`** (OpenAPI at `/openapi.json`).

* `GET /healthz` – liveness.
* `GET /topology` – op table, per-layer byte sizes, default budget, and
  `budget_hint.full_retention_peak_bytes`.
* `GET /samples?limit=N` – feature preview from the built-in dataset.
* `POST /submit` – the experiment. Body:

```json
{
  "budget_bytes": 95000,
  "seed": 20261206,
  "schemes": [
    {"name": "sqrt4", "retained_ops": [2, 5, 8, 11]},
    {"name": "root-only", "retained_ops": []}
  ]
}
```

`retained_ops` lists the op indices (table above; `-1` = batch input) whose
activations the scheme keeps from the first forward pass. Ops `-1`, the logits
(13) and the residual source (2) are always resident and are charged even if
not listed; the response reports any such op in
`implicit_residual_retained_ops`.

The response contains the baseline (peak, loss, gradient norm) plus one result
per scheme. An `ok` result has `gradient_check` (max abs/rel diff, `allclose`),
`mask_replay` (which masks were regenerated and whether their SHA-256 digests
match the first pass), and `extra_forward_layer_calls`. A stopped result has
`failure` with `reason`, `phase`, `op_index`, `attempted_bytes`, and
`over_by_bytes`.

## Byte accounting (the important part)

Shared budget: `POST` applies **one `budget_bytes` to every scheme** (default
`95 000`). Rules, applied identically to schemes and to the baseline:

1. Resident = float64 activation buffers + dropout masks live at the same time.
   Input (5,760), logits (864) and the logits gradient (864) are always charged.
2. A **retained** op keeps its activation from the first pass until its
   backward. Non-retained activations are freed as soon as the next op consumes
   them during the first pass.
3. **Masks are never retained.** A mask needed for a standalone backward is
   regenerated and charged as a temporary for that op only. A mask needed inside
   a recomputed segment is charged for the segment and freed when its op's
   backward is done.
4. **Recomputed activations** (from `checkpoint+1` through `op-1` inclusive) are
   live for the whole segment and charged, because backward through the segment
   consumes them.
5. Parameter gradients are not activations and are not charged.
6. An allocation that *would* exceed the budget is refused; peak is reported as
   the attempted value so the overage is visible.

`extra_forward_layer_calls` counts every layer forward re-executed during
replay. A dropout mask regeneration is a forward-like call but is excluded from
this count (it is reported separately via `mask_replay`).

## Run

```bash
docker compose up --build          # API on http://localhost:8000
docker compose --profile test up --build   # run pytest in a container
```

The API container is read-only and drops privilege escalation. No volumes are
needed.

## Measured results (seed 20261206, budget 95,000 B)

Baseline (full retention, no replay): peak **122,688 B**, loss 1.420437,
‖g‖ 5.074848. At this budget the full-retention scheme cannot run, which is the
point of the exercise.

| scheme | result | effective retained ops | peak bytes | extra fwd calls | max grad diff |
|---|---|---|---:|---:|---|
| full-retain | stopped | `[-1..13]` | 97,920 | – | first forward, op 9, 2,920 B over |
| root-only | stopped | `[-1, 2, 13]` | 99,648 | – | backward, op 9, 4,648 B over |
| seg8 | ok | `[-1, 2, 8, 13]` | 90,432 | 11 | 0.0 |
| sqrt4 | ok | `[-1, 2, 5, 8, 11, 13]` | 67,392 | 9 | 0.0 |
| no-residual | ok | `[-1, 2, 5, 8, 13]` | 62,784 | 10 | 0.0 |
| even5 | ok | `[-1, 2, 4, 6, 9, 12, 13]` | 76,608 | 8 | 0.0 |

Observations:

* `sqrt4` is the best trade-off among the passing schemes: the lowest peak
  among the four-checkpoint plans with 9 extra calls. `no-residual` is smaller
  only because it retains fewer checkpoints and therefore pays more replay.
* `root-only` (no explicit checkpoints) *fails* at 95,000 B while retaining
  nothing but the mandatory input/logits/residual: replaying the whole network
  in one segment needs more live memory than the budget. This shows that
  "retain the least" is not always the right answer.
* Every passing scheme's mask digests matched the first pass, and its gradient
  matched the baseline exactly (`max_abs_diff == 0.0`).

### Replay / budget checks

* All subsets of up to 8 retained ops (12,911 combinations) reproduce the
  baseline bit-for-bit with matching mask digests.
* A finite-difference check of the baseline gradient against central differences
  agrees to ≤ 2.5e-10, so the analytic backward itself is correct.
* Budget cut-off is exact: the sqrt4 peak is 67,392 B; a 67,392 B budget passes
  and 67,391 B fails with `attempted_bytes == 67,392`.
* Budget sensitivity: at 70,000 B only sqrt4 passes; at 95,000 B sqrt4 and seg8
  pass; at 124,000 B all four sample schemes pass.

## Tests

`pytest` (28 tests): baseline determinism and seed sensitivity, exact gradient
reproduction for every small subset, stateless mask replay, implicit residual
retention, hand-checked peaks for full-retention and sqrt4, exact budget cut-off,
mixed outcomes in one request, and the API contract (validation, uniqueness,
defaults, reproducibility).

## Notes / open items

* **Docker was not available in this environment** (`docker` and
  `docker compose` are absent), so `docker compose up` was not executed here.
  The compose file was parsed with a YAML loader, and the container command
  (`uvicorn app.main:app --host 0.0.0.0 --port 8000`) was run directly and
  exercised over HTTP (`/healthz`, `/docs`, `/submit`); the test suite passes
  with the same pinned requirements. A real image build remains to be verified
  on a host with Docker.
* Reported byte sizes are those of the actual NumPy buffers; they do not model
  allocator rounding, framework overhead or checkpoint storage inside autograd.
  The model is deliberately explicit-op (no framework autograd) so that the
  accounting is exact.
* Gradients are compared with `rtol=1e-11, atol=1e-12`; in practice they are
  bit-identical (max abs diff 0.0) because replay reuses the same float64 ops
  and the same stateless masks.
* The dataset is synthetic and small (36 sample batch); it is a correctness
  harness, not a trained model. Accuracy is not reported.
