# Phase 1 implementation and validation

## Source and preservation

The starting point was `qyu214/stats607-quadratic-gf`, branch
`project3-optimization`, commit `3d12a9234bab14620a4883a40fa068555eccf33b`.
Its `main`/`project2-baseline` branch was deliberately not used. The source was
inspected and its 25 tests passed before implementation (23.64 seconds, including
first-run import/font-cache overhead).

The new private repository is `qyu214/quadratic-dynamics-toolkit`. Its `main`
branch points to that unchanged Project 3 commit. Phase 1 changes are on
`feature/phase1-configurable-simulations`; they have not been merged.
No files or branches in the original repository were modified.

## What already existed and what changed

| Capability | Project 3 | Phase 1 addition |
| --- | --- | --- |
| Model | Diagonal spectra, independent exponents in the model constructor, truncated teacher, normalized B | One validated interface exposes alpha, beta, d, r and rs independently |
| Dynamics | Full-matrix student, trainable bias, RK45; low-rank RHS | Reused directly; added optional max_step/first_step keyword forwarding |
| Initialization | Gaussian W, paper or numeric std, normal/zero bias | Configurable per condition, with explicit saved seed sequence |
| Reproducibility | SeedSequence(seed,d,width,replicate); spawn multiprocessing | Same draws across order/worker changes and paired conditions |
| Experiments | Fixed Project 2 layouts and optimized study runner | JSON explicit combinations and one-parameter sweeps |
| Floors | Correct rank-aware mathematical helper | Actual teacher rank passed for every condition and retained in raw/summary records |
| Summaries | Grouped by d/alpha/beta/width; assumed full teacher rank | Full-settings condition IDs prevent accidental pooling; per-condition final times |
| Figures | Study-specific plotting scripts | Generic overlaid linear/log-log curves, pointwise intervals and rank floors |
| Artifacts | Raw trajectories, study metadata, study-specific outputs | Complete per-run bundle: input/resolved configs, conditions, raw, summaries, endpoints, metadata, PNG/PDF |
| Demo | One optimized trajectory | Three settings, three initializations each; old demo remains as demo-project3 |

New code lives in `src/experiment_config.py`, `src/experiments.py`, and
`src/comparison.py`. `src/dgps.py`, `src/methods.py`, `src/metrics.py`, all
original benchmark scripts/configs/results, and all existing tests remain unchanged.
`src/methods_optimized.py` only forwards optional step controls to the same RK45 call;
its equations, default tolerances, and risk evaluation are unchanged.

The new interface defaults to `rtol=1e-8`, `atol=1e-10`, matching the tight
Project 3 regression tests. Legacy entry points retain their original defaults.
No test tolerances were weakened and no tests were removed.

## How to run

After creating/activating a Python 3.13 virtual environment and installing
`requirements.txt`, use:

```bash
make demo
make experiment CONFIG=configs/phase1_beta_sweep.json WORKERS=2
make test
```

`make demo` compares `(alpha,beta,d,r,rs)` equal to `(0.35,0.35,32,32,8)`,
`(0.35,0.65,32,32,8)` and `(0.35,0.35,32,8,8)`, with three replicates each.
It prints the unique output directory under `results/experiments/`.
The README documents all settings, the JSON and Python interfaces, and replay.

## Validation results

The combined suite passed **87 tests** (25 unchanged original + 62 new) with
no warnings after updating a new test's CSV loading for current pandas.
The first complete run took 10.92 seconds on this machine. Tests cover:

- Invalid dimensions/ranks/grids/tolerances, unknown settings, and ambiguous specs.
- Independent exponents, explicit combinations, sweep expansion, and config replay.
- Rank-deficient normalization and oracle floors using explicitly constructed
  minimizing students, including rs >= r and rs > d.
- Dense/optimized vector field and trajectory agreement for full/truncated ranks.
- Exact agreement with the Project 3 runner under identical settings.
- Repeatability, changed seeds, paired conditions, reversed condition order,
  and exact serial/two-process agreement.
- Grouping across ranks, initialization scales, and tolerances; means, sample SD,
  MCSE, endpoint times, single-replicate missing uncertainty, and duplicate rejection.
- Explicit time grids, optional step controls, complete artifact generation,
  exact CSV numeric replay, failure recording, and overwrite protection.

The CLI demo saved 9 trajectories and 549 time-point rows. The first recorded run
used 0.394 seconds for simulation and 1.017 seconds for simulation, summaries,
metadata and both PNG/PDF plots (excluding Python startup). Both figure scales
were inspected visually. The beta-sweep CLI was also exercised with two workers.

### Numerical agreement with the actual Project 3 source

A separate check loaded `src/methods_optimized.py` directly from the pinned
Project 3 Git commit and reran all nine demo trajectories plus the sensitive
`d=256, r=256, rs=128, T=160` case with 101 saved times, at
`rtol=1e-8`, `atol=1e-10`. Across all 650 saved observations:

| Reference | Maximum absolute risk difference | Maximum absolute bias-mismatch difference |
| --- | ---: | ---: |
| Pinned Project 3 optimized solver | 0 (exact equality) | 0 (exact equality) |
| Preserved dense solver | 6.661e-16 | 4.263e-13 |

These are measured comparisons on one platform, not a guarantee of bit-for-bit
agreement across platforms or dependency versions. The raw validation measurements
are recorded in `docs/phase1_validation.json`.

A five-repeat alternating-order timing check after warm-up, using
`d=256, rs=64, T=160`, the same tight tolerances, and one BLAS thread, gave medians
of **0.772714 s** for the pinned Project 3 optimized solver and **0.771603 s**
for the current optimized solver. This shows no observed regression in that case;
the full historical performance benchmark suite was preserved but not rerun.

Environment: Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1,
Matplotlib 3.11.2 on macOS ARM64. Make limits BLAS threads for tests and experiments.

## Limitations and next steps

Only commuting diagonal PSD teacher/covariance models are supported. The framework
uses Gaussian student initialization and the two existing bias initialization
modes. It retains RK45 and full student-matrix trajectories. Noncommuting models,
online SGD, GUI/notebook work, and automatic theoretical scaling-law verification
are intentionally outside Phase 1.

Raw results contain sampled risks and bias mismatches, not every W(t) matrix or
solver internal step. Full settings and seeds reproduce the initialization.
All results are currently collected in memory, and failed runs are marked but
cannot resume. Each run records dependency versions; dependencies are not locked,
so cross-platform/long-term replay should use the recorded environment.

Original analysis and figure entry points still target the original full-rank
study layouts. New rank-varying studies must use the new experiment runner, which
computes the correct floors and condition-specific grouping. The rank floor is
an oracle capacity bound, not evidence of finite-time convergence.

Confidence bands are pointwise t intervals across random initializations. With
one replicate they are undefined; paired conditions require separate paired
analysis to estimate uncertainty in their differences. Log plots omit zero time,
nonpositive quantities, and intervals whose lower bound is nonpositive; saved
numeric results are not clipped.

No unresolved correctness failures were observed in the tested Phase 1 scope.
