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
app/data.py       synthesised 3-class vibration samples + FFT/statistical features
app/model.py      explicit per-op forward/backward ops; residual add + dropout
app/runner.py     retention-plan simulator, exact byte accounting, replay,
                  cooperative deadline checks + latency hook seam
app/deadline.py   shared millisecond deadline / DeadlineExpired primitive
app/main.py       FastAPI app (/docs, /topology, /samples, /submit,
                  deadline-bounded orchestration)
tests/            pytest suite (replay fidelity, budget cut-off, API contract,
                  deadline on-time / baseline-timeout / mid-scheme-timeout)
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

### Optional millisecond deadline (`deadline_ms`)

`POST /submit` accepts an optional positive integer `deadline_ms`
(`>= 1` millisecond; the deprecated alias `timeout_ms` is accepted and must
agree if both are sent). It is one **shared wall-clock cutoff counted from
request acceptance** (stamped by an HTTP middleware before body handling),
used by the whole order:

1. the full-retention baseline is computed first;
2. the schemes are then tried strictly in submission order;
3. baseline and every scheme check the same deadline at every operator
   boundary.

When the field is **omitted**, the endpoint runs the original synchronous
path and returns the original `SubmitResponse` shape (exactly the four
top-level keys `budget_bytes, seed, baseline, results`; all existing tests
unchanged).

When `deadline_ms` is present, the response is a `TimedSubmitResponse` that
adds `deadline` (a `DeadlineReport`), `baseline_status`
(`completed`/`timeout`) and echoes `deadline_ms`; `baseline` is `null` with an
explicit `deadline.baseline_failure` when the baseline missed the cutoff.
`results` always contains one slot per scheme **in submission order**:

* a scheme that finished before the cutoff is returned exactly as on the
  unbounded path — `ok`, `budget_exceeded` or `invalid` (byte-over-budget
  schemes are normal completed outcomes and are reported);
* an unfinished slot is `status: "timeout"` with
  `failure.reason: "deadline_timeout"` (plus `phase`, `op_index`,
  `deadline_ms`, `elapsed_ms`, `not_started`), and the aggregate
  `deadline.scheme_states` / counts (`schemes_completed`,
  `schemes_timed_out`) mirror the packet.

The packet is returned **at the cutoff even if the worker is still inside an
operator**. The in-flight NumPy operator is allowed to finish its wrap-up
(threads cannot be killed safely); the next operator-boundary check stops the
order, and any result the worker publishes after the packet is built is
classified as late (`finished_at > cutoff`) and discarded. The endpoint does
not join the worker thread. All timeout scenarios still return HTTP 200 (the
partial packet is the useful result for the release script); malformed
`deadline_ms` values return 422 and duplicate scheme names still return 400.

Example bounded request:

```json
{
  "deadline_ms": 250,
  "budget_bytes": 95000,
  "seed": 20261206,
  "schemes": [
    {"name": "sqrt4", "retained_ops": [2, 5, 8, 11]},
    {"name": "root-only", "retained_ops": []}
  ]
}
```

`/docs` (Swagger UI) and `/openapi.json` expose the optional positive-integer
field (with a 250 ms example) and the legacy/timed union response; use
**Try it out** to call `/submit` interactively.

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
docker compose up --build          # API on http://localhost:8000  -> /docs
docker compose --profile test up --build   # run the 43-test suite in a container
```

Equivalent direct run (used in this environment because no Docker engine is
present):

```bash
pip install -r requirements.txt                 # numpy 2.4.6 / fastapi 0.165.2 / uvicorn 0.55.0
uvicorn app.main:app --host 0.0.0.0 --port 8000 # same CMD as the Dockerfile
pytest                                          # pytest.ini sets pythonpath=.
```

The API container is read-only and drops privilege escalation. No volumes are
needed. `pytest.ini` sets `pythonpath = .` so the console `pytest` entry point
used by `Dockerfile.test` / the compose `tests` service resolves the `app`
package with `WORKDIR /app`.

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

### Deadline feature: implementation and measured verification

**Implementation.** `app/deadline.py` defines `Deadline` (one absolute
`perf_counter` cutoff per order, with `check(stage, op)` at operator
boundaries) and `DeadlineExpired`. Every loop in `baseline_gradient` and
`run_scheme` calls the `_boundary(deadline, stage, op)` helper before an
operator runs — baseline forward/backward, scheme first forward, replay
recompute and replay backward. `app/main.py` stamps acceptance in an HTTP
middleware, and for a bounded request starts one daemon worker thread
(`_order_worker`) that runs the baseline then the schemes in order against the
shared `Deadline`; the request thread waits on a `threading.Event` for at most
the remaining milliseconds (converted to seconds for `Event.wait`), then
builds the packet from locked per-slot snapshots. A slot is included with its
real result only when its publication timestamp is `<= cutoff`; otherwise an
ordered `timeout` slot is synthesised. The worker keeps running until its next
boundary check raises/returns; results it publishes after the cutoff are never
read into the response. With no `deadline_ms` the endpoint calls the original
synchronous `_submit_legacy` path and returns the original model.

**Deterministic timeout tests.** The real operators take ~0.3–1 ms each and
the baseline ~0.5 ms, so millisecond cut-offs against the unmodified workload
are fast but not ideal for asserting mid-run behaviour. `app/runner.py`
exposes a `op_boundary_hook(op, stage)` seam (module global, `None` in
production); `tests/test_deadline.py` installs sleeping hooks to make the
three required scenarios deterministic with wide timing margins. The suite
was run 12 consecutive times with all 15 deadline tests passing each time, and
the full suite (43 tests) passed repeatedly via both `python -m pytest` and the
console `pytest` entry point.

**Live HTTP measurements** (uvicorn 0.55.0, Python 3.11.2, pinned deps, this
host; driver over real sockets, numbers from the final code):

| scenario | deadline | injected delay | client wall | packet `response_elapsed_ms` | outcome |
|---|---:|---:|---:|---:|---|
| on-time mixed batch (4 schemes, 2 budget stops) | 5,000 ms | none | 6.7 ms | 4.95 ms | baseline completed; 4/4 reported, statuses `budget_exceeded/ok/ok/budget_exceeded` |
| real fast workload, aggressive cutoff | 1 ms | none | 2.9 ms | 1.02–1.12 ms | baseline `timeout`; both schemes `timeout` in order (reproduced in repeated runs) |
| **baseline timeout** | 80 ms | 250 ms at `baseline_forward` op 3 | 82.3 ms | 80.13 ms | `baseline=null`, `baseline_failure.phase=baseline_forward op=3`; 2/2 schemes `timeout` (`not_started`); hook log proves no scheme boundary ever ran |
| **mid-scheme timeout** | 120 ms | 250 ms at `replay_recompute` op 6 of `sqrt4` | 122.6 ms | 120.43 ms | baseline done at 4.3 ms; earlier `cp6 [6]` scheme `ok` (peak 81,216 B, 11 calls, diff 0.0); `sqrt4-slow` `timeout` at `replay_recompute op 6`; trailing `root-tail` `timeout not_started`; hook log shows exactly two first passes and the blocked op as the last hook — the trailing scheme never started |
| same injected slowness, generous cutoff | 5,000 ms | two 250 ms blocks | 514.5 ms | 512.68 ms | all 3 schemes complete (`cp6` ok, `sqrt4` ok 67,392 B/9 calls, `root` budget_exceeded) — proving the delays alone do not cause timeouts |

The live server logs contain no tracebacks across these requests. Compose
configuration was validated with the standalone Compose v5.8.1 binary
(`docker-compose config` and `--profile test ... config --quiet`, both rc=0);
no Docker engine/socket exists in this environment, so an actual image build
and `docker compose up` remain to be run on a Docker host.

## Tests

`pytest` — **43 tests** (28 original + 15 in `tests/test_deadline.py`).
Original coverage: baseline determinism and seed sensitivity, exact gradient
reproduction for every small subset, stateless mask replay, implicit residual
retention, hand-checked peaks for full-retention and sqrt4, exact budget cut-off,
mixed outcomes in one request, and the API contract (validation, uniqueness,
defaults, reproducibility).

New deadline coverage (`tests/test_deadline.py`):

* no-deadline response has exactly the original four top-level keys and keeps
  explicit null fields; `deadline_ms=0/-1/non-integer` -> 422; `timeout_ms` alias
  works and alias conflict -> 422; `/docs` and `/openapi.json` expose the
  optional field (minimum 1, null branch), example and the union response model;
* on-time deadline reports all outcomes (including byte-exceeded schemes) and
  matches the unbounded results field-for-field;
* baseline timeout returns at the cutoff before the slow operator finishes,
  marks the baseline explicit timeout and every scheme timeout in submission
  order, and stops before any scheme runs;
* mid-scheme timeout keeps the earlier completed scheme's full result, marks
  the in-flight and trailing schemes timeout in order with stage/op detail,
  and discards the late worker work (verified via the hook call log);
* runner-level `Deadline` clock semantics, `baseline_gradient` raising
  `DeadlineExpired`, and `run_scheme` returning a `timeout` result dict;
* unexpected worker failure -> 500; eight concurrent bounded orders stay
  isolated.

## Notes / open items

* **Docker engine is still not available in this environment** (no `docker`
  CLI/daemon and no `/var/run/docker.sock`; only the standalone Compose
  client was fetched, and `docker compose config` / `--profile test config`
  validate the compose file with rc=0). Therefore `docker compose up --build`
  and the containerized pytest profile were not executed here. The API was run
  with the exact Dockerfile CMD (`uvicorn app.main:app --host 0.0.0.0 --port
  8000`, plus the console `uvicorn` entry point) on Python 3.11.2 with the
  pinned requirements installed (`numpy 2.4.6`, `fastapi 0.165.2`,
  `uvicorn[standard] 0.55.0`, `pytest 9.2.0`, `httpx 0.29.0`); `/healthz`,
  `/docs` (Swagger UI), `/openapi.json` and `/submit` were exercised over
  real HTTP, and all 43 tests pass via the console `pytest` (the
  `pythonpath = .` entry in `pytest.ini` fixes package resolution for the
  Docker test CMD). A real image build / compose run on a Docker host remains
  the main remaining verification.
* **Deadline granularity is cooperative at operator boundaries.** A single
  operator that runs far past the cutoff cannot be killed mid-call in a
  Python thread; the API still returns at the cutoff, the operator finishes,
  and the next boundary stops the order. The shipped operators are
  sub-millisecond, so a `deadline_ms` of 1–2 against the real workload
  deterministically cuts the baseline (measured); the injected-hook tests use
  80–150 ms cutoffs with 250 ms blocking operators for unambiguous
  mid-run coverage.
* **Cutoff-timeout slots carry placeholder accounting** (`peak_bytes=0`,
  `extra_forward_layer_calls=0`, empty mask replay) because the packet is not
  allowed to wait for the interrupted worker; the `failure` detail records
  `phase`/`op_index`/`elapsed_ms`. The runner's own timeout result (returned
  when a direct caller passes a deadline, or produced by the worker just after
  the cutoff) keeps the partial tracker peak and verified mask digests; over
  HTTP such late publications are excluded by the `finished_at <= cutoff`
  rule and discarded from the packet.
* The bounded endpoint is synchronous and occupies one Starlette/anyio
  worker thread for up to `deadline_ms`; when the order finishes early the
  wait returns as soon as the worker signals completion, so a large deadline
  only matters if work is genuinely stuck. The default thread pool is 40
  workers, which is ample for this lab but a high-throughput deployment would
  want an async/process-pool or queue-based design. Each request otherwise
  uses independent state and deterministic per-seed parameters; concurrent
  bounded orders were tested for isolation.
* `deadline_ms` is the canonical field; `timeout_ms` is accepted as a
  compatibility alias (both must agree). The `op_boundary_hook` module seam
  exists for deterministic timing tests/demos and is `None` unless a test or
  launcher installs it; production behaviour is unchanged when it is unset.
* Reported byte sizes are those of the actual NumPy buffers; they do not model
  allocator rounding, framework overhead or checkpoint storage inside autograd.
  The model is deliberately explicit-op (no framework autograd) so that the
  accounting is exact.
* Gradients are compared with `rtol=1e-11, atol=1e-12`; in practice they are
  bit-identical (max abs diff 0.0) because replay reuses the same float64 ops
  and the same stateless masks.
* The dataset is synthetic and small (36 sample batch); it is a correctness
  harness, not a trained model. Accuracy is not reported.
