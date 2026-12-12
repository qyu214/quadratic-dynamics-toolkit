> Historical validation record, preserved without changing the measurements. See [FINAL_VALIDATION.md](FINAL_VALIDATION.md) for the December 11 submission checks and [../README.md](../README.md) for current scope.

# Final project validation

Starting point: integrated branch `feature/constrained-parameter-sweeps`,
commit `c110b1f`. Work is isolated on `feature/final-project-validation`.
The GF solver, optimized RHS, normalization, rank floors, initialization,
configuration validator and experiment runner source are unchanged.

## Streamlit changes and verification

The collapsed **Advanced Numerical Settings** section exposes the existing
method (`RK45`, `DOP853`, `LSODA`), risk evaluator (`auto`, `blocked`, `dense`),
state storage (`retained`, `stream`), `rtol` and `atol`. Defaults remain **RK45,
auto, retained, 1e-8, 1e-10**. Bias timescale stays 0.05. The existing validator
rejects zero/too-small tolerances and LSODA above 2048 state variables. No
numerical defaults or validation thresholds were relaxed.

Settings apply to all conditions in each of the four existing modes. Results
and downloads keep the completed run's configuration while controls are edited.
The existing stale-results notice indicates the difference. Only **Run
Simulation** invokes the backend. Saved solver diagnostics are now also visible
in an expandable results table, in addition to their CSV download.

The starting 217-test suite passed in 25.15 s. The final complete suite passed
**228 tests in 32.66 s**, with all previous cases retained. Ten new UI tests
exercise defaults, every experiment mode, all numerical controls, invalid
tolerances, the small-system LSODA path, persistence/replay, and unchanged
saved results during plotting/download actions. One new test independently
checks the exact requested scenario's common and attainable rank floor.

Full-size Streamlit AppTest validation additionally ran the requested experiment
twice, once per storage mode, using the real backend and the existing large-run
acknowledgment. Execution count was exactly two. Changes to solver, evaluator,
tolerances, axes and risk-minus-floor view, plus figure/diagnostic downloads and
ZIP preparation, caused no additional simulations. Both UI bundles matched
their corresponding backend runs. AppTest exercises the real application script;
it does not replace a manual browser rehearsal on the presentation laptop.
The updated local Streamlit server also started successfully and returned `ok`
from its health endpoint.

## Requested experiment

The complete configuration is
[`configs/final_project_validation.json`](../configs/final_project_validation.json).

| Setting | Value |
|---|---|
| Constraint | alpha + beta = 0.7 |
| beta | 0.1, 0.35, 0.6 |
| Derived alpha | 0.6, 0.35, 0.1 (float64 rounding retained) |
| d, r, rs | 256, 128, 32 |
| Maximum GF time | 80 |
| Output grid | 161 points: zero plus 160 geometric points from 0.02 to 80 |
| Initializations | Three replicates, seed 20261019, paper weight scale, normal bias |
| Solver | RK45, rtol=1e-8, atol=1e-10, delta=0.05 |
| Step controls | Existing unbounded max_step and automatic first_step |
| Execution | One worker, one BLAS thread |

Three model replicates were chosen for the demo. The three separate timing
repeats reuse those same seeds; they are not nine independent statistical
replicates. Each run has nine trajectories and **1,449 saved observations**.
Both conditions and storage modes pair the original `SeedSequence(seed,d,rs,rep)`.
Every run saves the original recipe, resolved conditions, raw trajectories,
summaries, endpoints, solver diagnostics, metadata and PNG/PDF figures.

## Independent rank-floor checks

For the normalized diagonal model, the nonzero covariance-weighted teacher
eigenvalues are

    s_i = i^(-(alpha+beta)) / sqrt(sum_{j=1}^r j^(-2(alpha+beta))), i <= r.

Holding alpha+beta=0.7 and r=128 therefore fixes this spectrum across all three
conditions. The representational rank-32 floor is

    R_floor = sum_{i=33}^{128} i^(-1.4) / sum_{i=1}^{128} i^(-1.4)
            = 0.09563180735666506 (float64).

The backend reports `0.09563180735666503` for all three conditions. We also
computed the tail directly from each constructed `lam * diag(B)` spectrum,
checked unit normalization and exactly 128 nonzero teacher entries, and built
an explicit rank-32 student with optimal free bias. The original dense risk
function evaluates that student's risk at the same floor to floating-point
precision. No full-rank normalization or sum through d=256 was substituted.
The [floor table](../results/final_project_validation/rank_floors.csv) retains all
three calculations. The assertion uses rtol=1e-14 and atol=1e-15.

Equal floors do not imply equal dynamics: covariance weighting and the effective
initialization still vary with beta. At T=80 the retained-mode endpoint means
across the three initializations are:

| beta | Mean risk | Mean gap above floor | Mean absolute bias mismatch |
|---:|---:|---:|---:|
|0.1|0.096435|0.000803|about 1.1e-5|
|0.35|0.099369|0.003738|about 7.0e-5|
|0.6|0.117729|0.022098|about 5.2e-4|

All saved values are finite. The minimum observed gap is 0.00076663. These
finite-time results remain above the common floor; the floor is a capacity
bound, not an assertion that GF has converged by T=80. Exact values and sample
uncertainty appear in the saved endpoint/summary CSVs.

## Retained versus streaming RK45

Across every beta, seed and saved time in all timing repeats, the maximum saved
risk difference and signed bias-mismatch difference were **both exactly zero**
on this environment. The validation uses rtol=1e-12 and atol=2e-14 for cross-mode
comparison and separately checks seed pairing and solver work. Exact equality
here is a measured result, not a cross-platform guarantee for all experiments.

Both modes used **53,154 RHS evaluations and 8,856 accepted internal steps** per
nine-trajectory experiment. The 1,449 saved observations are a different count.
No risk cancellation fallback was needed in this nonzero-floor scenario.

| Metric, median of 3 fresh processes | Retained | Streaming |
|---|---:|---:|
| Simulation and row-collection time | 2.462 s | 2.509 s |
| Complete experiment, including summaries/CSV/figures | 3.023 s | 3.067 s |
| Process peak RSS after simulation, before plotting | 199.7 MiB | 174.0 MiB |
| Complete process peak RSS | 244.1 MiB | 225.1 MiB |
| Largest accumulated sampled-weight array | 10.06 MiB | 0 MiB |

Streaming reduced simulation-phase peak RSS by about **13%** but was about 2%
slower in this modest state-size case. It is a memory choice here, not a runtime
optimization. Zero accumulated output-state storage does not mean zero solver
workspace. RK stages, interpolants, current weights and RHS temporaries remain.

Memory uses `getrusage` process high-water marks, including Python/library
imports (about 169 MiB before simulation). The process is fresh for each timing
repeat. The simulation sample is taken before summary generation and plotting;
the final sample includes them. No claim is made about UI-process memory or
aggregate parallel RSS. Timings exclude child import/startup and reflect this
macOS arm64 machine with single-threaded BLAS, not a hardware-independent bound.

![Retained and streaming comparison](../results/final_project_validation/retained_streaming_comparison.png)

Raw measurements and min/median/max are in
[`performance.csv`](../results/final_project_validation/performance.csv) and
[`performance_summary.csv`](../results/final_project_validation/performance_summary.csv).
[`paired_differences.csv`](../results/final_project_validation/paired_differences.csv)
contains pointwise comparisons, including signed bias values.

## Tolerance sensitivity

Agreement between storage modes does not by itself establish integration
accuracy. An additional paired streaming RK45 run used rtol=1e-10 and atol=1e-12.
Relative to the unchanged defaults, maximum changes over the entire saved grid
were **1.65e-7 in risk** and **6.93e-7 in bias mismatch**. At T=80, maximum changes
were approximately **3.48e-12 in risk** and **1.94e-7 in bias mismatch**.

This is a tolerance-sensitivity check, not a certified error bound or exact
reference solution. Default tolerances are adequate for the displayed risk
comparisons in this experiment. Quantitative claims about very small bias
mismatch need tighter convergence checks; its relative error can matter even
when risk is stable. No tolerances were changed to obtain a speedup.

## Reproduction and demo essentials

Use Python 3.13 and install the UI dependencies for the full test suite. The
tested versions are NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, Matplotlib 3.11.2,
Streamlit 1.67.0 and pytest 9.2.0. Streamlit requires Python >=3.11; the exact
tested NumPy/SciPy versions require >=3.12. The full package/platform/source
snapshot is in [environment.json](../results/final_project_validation/environment.json).
`pip check` found no broken requirements. The optional
[`requirements-demo.txt`](../requirements-demo.txt) records exact installed
versions; normal CLI/UI requirement files are unchanged.
Installing that snapshot in a new, isolated Python 3.13 environment succeeded.
The complete suite in that fresh environment passed **228 tests in 53.51 s**,
and its `pip check` also found no broken requirements. This verifies a clean
installation on the same macOS machine, not portability to every platform.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
make test
make demo-final
make ui
```

`make demo-final` was run successfully and saves a standard bundle under
`results/experiments/`, so it is offered in the UI's saved-run picker. For a live
rerun, select Constrained sweep, enter the table above, leave the advanced
defaults, acknowledge the existing d=256 workload warning, and click Run.
Alternatively open the saved run and show its **Configuration & downloads** tab
alongside the curves. Loading results does not populate the draft controls;
the application explicitly distinguishes saved settings from current controls.

Essential for the presentation:

1. Rehearse on the presentation laptop with the tested environment and a fixed
   Git revision. The observed complete experiment is about three seconds here;
   confirm timing locally before relying on a live run.
2. Keep the saved bundle and PNG/PDF figures available offline. The exact seed,
   rank, grid and numerical settings belong with any reported figure.
3. Explain the shared floor and differing finite-time dynamics. Use **Risk minus
   floor** to compare convergence without implying that all curves reached zero.
4. Keep numerical controls at the validated defaults for the core demonstration.
   Changing settings updates the draft only; deliberately rerun before describing
   a curve as coming from those settings.
5. Run the full UI-enabled suite and the validation command on any revised
   numerical/dependency environment before approving that revision for the demo.

To repeat the complete measurement and UI validation in a fresh output folder:

```bash
make validate-final VALIDATION_DIR=results/final-validation-recheck
```

The command uses three timing repeats, three model replicates, one tighter run,
and two full-size UI runs. It refuses to overwrite existing validation results.
`--skip-ui` exists on the underlying script for CLI-only environments, but was
not used for the reported validation. `make validate-final` was command-checked;
the underlying driver was executed directly with the same thread settings.

## Remaining issues and scope

There are no failing tests or known blockers for this validated local demo.
Cross-platform installation and hosted CI remain separate verification gates;
there is no GitHub Actions workflow checked in. The application remains a
synchronous local UI, with no cancel/resume or background job queue. For larger
unvalidated runs, resource use can exceed the demonstrated case; keep a saved
result available for presentations. Three model replicates illustrate dynamics
but are not a large statistical study.

The integration is still pending approval. See
[the PR dependency and consolidation plan](INTEGRATION_PLAN.md). Main, the four
existing PRs, the original Project 3 repository and the earlier UI worktrees were
not modified. This task adds no SGD, noncommuting model or HPC backend.
