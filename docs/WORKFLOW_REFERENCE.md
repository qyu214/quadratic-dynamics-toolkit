# Workflow reference (historical snapshot)

This is the detailed pre-finalization README, preserved for its configuration and UI reference. For the current submission, installation instructions, scientific results and scope, use [README.md](../README.md), [FINAL_SUBMISSION.md](FINAL_SUBMISSION.md) and the December validation record. Branch, deadline and test-count statements below describe earlier deliveries. Markdown links have been adjusted for this file's location; shell commands still run from the repository root.

# Quadratic Network Learning Dynamics

A reproducible simulation toolkit for the STATS 607 Final Project. It
compares population gradient-flow learning curves for commuting, diagonal
teacher/covariance models. Choose conditions in JSON or use the optional Streamlit
research interface without editing Python.

This repository starts from the latest Project 3 branch of
[`qyu214/stats607-quadratic-gf`](https://github.com/qyu214/stats607-quadratic-gf/tree/project3-optimization),
commit `3d12a9234bab14620a4883a40fa068555eccf33b`. It retains the original
solvers, studies, performance optimizations, benchmarks, results, and tests.
The original repository is unchanged. Phase 1 development is on
`feature/phase1-configurable-simulations`; numerical performance work builds on it
on `feature/performance-numerics`. The constrained-sweep branch combines that
backend with `feature/streamlit-research-ui`. Final integration and validation
are prepared on `feature/final-project-validation`; `main` remains the Project 3
baseline until the consolidated change is approved.

**November 18 review delivery:** the accompanying ZIP contains the latest local
fixes, report and checked submission example. These changes have not yet been
uploaded to GitHub; the remote branch is still at `0cbb423e`. Use this ZIP for
the workflow below until the remote update is explicitly authorized. Its
manifest records the base revision and checksums for every delivered file.

## Final-project deliverables

| Item | Where to start |
| --- | --- |
| Course report (three pages) | [report/report-YU.pdf](../report/report-YU.pdf); [editable source](../report/report-YU.md) |
| Self-contained, checked example | `make submission-demo` or `python -m scripts.submission_demo` |
| Submission requirements and exact branch | [docs/FINAL_SUBMISSION.md](../docs/FINAL_SUBMISSION.md) |
| Five-minute English talk with Chinese prompts and Q&A | [docs/PRESENTATION_NOTES.md](../docs/PRESENTATION_NOTES.md) |
| Current audit, fixes and verification evidence | [docs/FINAL_PROJECT_AUDIT.md](../docs/FINAL_PROJECT_AUDIT.md) |
| Portable code/report ZIP | `make submission-package` prints a new archive path under `dist/` |

The repository is currently private. A source ZIP includes the code, dependency
files, examples, tests, report and saved evidence, and can be used without GitHub
access. Do not submit a private repository URL without confirming grader access.
The archive contains a SHA-256 manifest and excludes `.git`, virtual environments,
caches and ad hoc run directories.

`make submission-demo` runs the complete three-condition final example and then
replays its saved resolved configuration. It validates files, counts, time grids,
finite outputs, independent rank floors and exact same-environment replay. Each
run contains nine trajectories and 1,449 observations. The new output folder has
`run/`, `replay/`, `rank_floors.csv` and `acceptance.json`; the last file records
`status: passed` only after every check succeeds. Use `make demo-final` for a
single saved run that is immediately selectable in the UI.

The included PDF is ready to open. To edit and rebuild it, install the optional
report dependencies and run `make report`:

```bash
python -m pip install -r requirements-report.txt
make report
make submission-package
```

## Quick start

Python 3.12 on Linux and Python 3.13 on macOS have been exercised. The latest
fresh Linux environment passed all 236 numerical, replay and UI tests with no
warnings; see the audit for the exact scope. The Streamlit UI requires Python
3.11 or newer, while the current exact numerical snapshot requires Python 3.12
or newer. Windows has not been tested.

```bash
# Unzip the delivered source archive first.
cd quadratic-dynamics-toolkit
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ui.txt
make test
make demo
```

For a CLI-only installation, use `requirements.txt` instead of
`requirements-ui.txt`. The earlier integrated implementation remains available
on GitHub's `feature/final-project-validation` branch; the new deliverables in
this review snapshot are pending an authorized remote update.

The demo runs three conditions, each with three random initializations:

| Condition | alpha | beta | d | r | rs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full teacher | 0.35 | 0.35 | 32 | 32 | 8 |
| Steeper covariance | 0.35 | 0.65 | 32 | 32 | 8 |
| Truncated teacher | 0.35 | 0.35 | 32 | 8 | 8 |

It uses 61 saved times through `t=40` and tight tolerances. This is a small
laptop example, not the full benchmark. The command prints its output folder:
`results/experiments/phase1_demo-<UTC timestamp>/`. Open
`figures/learning_curves_linear.png` or `figures/learning_curves_loglog.png` there.
Each run gets a new folder, so rerunning the demo preserves previous results.

## Interactive research interface

Install the optional UI dependency into the same virtual environment, then start
the local app:

```bash
python -m pip install -r requirements-ui.txt
make ui
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your browser. The server
stays in the terminal; press Ctrl-C there to stop it. `make ui UI_PORT=8502`
selects another port. The server listens only on localhost, disables usage
telemetry, and does not require a Streamlit account. The CLI-only installation
still needs just `requirements.txt`.

The starting settings are deliberately small: `d=16`, `r=8`, `rs=4`,
`alpha=beta=0.35`, `T=10`, 41 saved times and two initializations. The sidebar
also exposes the master seed, Gaussian initialization scale, normal/zero bias,
linear/log/explicit time grids, and worker count. The UI defaults remain RK45,
`auto` risk evaluation, `retained` storage, `rtol=1e-8`, `atol=1e-10` and
`delta=0.05`.

The optional **Advanced Numerical Settings** sidebar section exposes the existing
solver method (`RK45`, `DOP853`, or small-system `LSODA`), risk evaluator
(`auto`, `blocked`, `dense`), state storage (`retained`, `stream`), `rtol`, and
`atol`. These settings apply to every condition in any experiment mode. Invalid
tolerances or unsupported LSODA state sizes disable Run using the backend's
existing validation. The bias timescale stays at 0.05.

Editing a numerical control never starts integration. After a completed run,
its plots and downloads continue to represent its saved settings; a notice
identifies changed controls. Press **Run Simulation** to compute the edited
settings. **Results tables → Solver diagnostics** shows the saved run's solver
work and timings, which can also be downloaded as CSV.

Choose one of four modes:

1. **Single simulation:** run the sidebar settings and requested replicates.
2. **Single-parameter sweep:** choose a parameter and enter comma-separated
   values, for example beta `0.1, 0.35, 0.6` or rank `2, 4, 8`. Every other setting
   stays fixed. Integer settings reject fractional values rather than rounding.
3. **Custom comparison:** edit the table, add rows at its bottom, or select rows
   to delete. Blank cells inherit the sidebar settings. Each row can override
   alpha, beta, d, r, rs, maximum time, initialization std, bias mode, replicates,
   and seed. Use `paper` or a positive number in the initialization-std column.
   Table edits are preserved when switching modes. Labels and conditions must
   be unique; use replicates instead of repeating an identical condition.
4. **Constrained sweep:** choose **α + β = c** or **α + 2β = c**, enter `c`
   and comma-separated beta values, then inspect the expanded preview. Alpha is
   derived for every beta. Shared alpha/beta controls are disabled in this mode;
   all other shared settings, replicates and seeds still apply.

The preview shows the resolved conditions and number of trajectories. Invalid
settings disable **Run Simulation** and display the validation error. Larger
configurations show a workload warning and require acknowledgment for those
settings. This is a heuristic, not a runtime estimate or a memory guarantee.
The existing Phase 1 runner starts **only** when you press **Run Simulation**.

After completion, the learning-curves tab lets you switch linear/log-log axes,
choose population risk or **risk minus its corresponding rank floor**, hide
conditions, and toggle floors and pointwise 95% intervals. All of these actions
use the completed run's summaries; none reruns the solver. Subtracting the floor
also shifts each condition's confidence limits by that floor. Zero/negative gaps
and `t=0` are omitted on log axes without clipping saved data.

Results remain visible while you edit the next experiment. A notice identifies
when the controls differ from the displayed run. A failed run shows an error and
keeps the last completed result available. Use **Open a saved run** in the sidebar
to revisit any Phase 1 experiment in `results/experiments/` without recomputation.
This also works after closing and reopening the app.

Use **Download displayed PNG/PDF** for the currently selected plot. The
configuration/downloads tab offers raw CSV, summaries, endpoints, input and
resolved JSON configurations, conditions, solver diagnostics (when available),
and reproducibility metadata. You can
also prepare a complete ZIP. The ZIP contains the saved Phase 1 bundle and its
original risk figures; the displayed gap/filtered figure is downloaded separately.
Downloads always refer to the completed run, not unsimulated changes in the controls.

Every UI run saves the same Phase 1 files listed below to a unique folder under
`results/experiments/`. Resolved configurations can be replayed with the CLI.
The session retains one active run and up to eight rendered plot variants;
completed runs remain on disk. Large runs and downloads are held in memory.
The UI is a synchronous local research tool, with no background job queue,
cancel/resume workflow, or remote multi-user deployment setup.

With UI dependencies installed, `make test` includes the Streamlit integration
suite. For focused checks:

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/test_ui_support.py tests/test_streamlit_app.py
```

The Streamlit test module is skipped when the optional dependency is absent.
See [docs/STREAMLIT_REPORT.md](../docs/STREAMLIT_REPORT.md) for exactly what was verified.

## Configure an experiment

Edit a copy of [configs/phase1_demo.json](../configs/phase1_demo.json). `base` sets
shared settings; each entry in `conditions` overrides any of them independently.
For example:

```json
{
  "study_id": "my_comparison",
  "base": {"d": 32, "r": 16, "rs": 8, "alpha": 0.35, "beta": 0.35,
           "time_max": 40, "replicates": 3, "seed": 123},
  "conditions": [
    {"label": "reference"},
    {"label": "different teacher", "alpha": 0.8, "r": 8},
    {"label": "different covariance and width", "beta": 0.6, "rs": 16}
  ],
  "workers": 1,
  "plot_scales": ["linear", "loglog"]
}
```

To vary just one parameter, replace `conditions` with:

```json
"sweep": {"parameter": "beta", "values": [0.1, 0.35, 0.6]}
```

`alpha` stays fixed in an ordinary sweep. For a coupled spectral constraint,
use `constrained_sweep` as described below.
`sweep` accepts any simulation setting listed below; it does not form a Cartesian
product. Provide only one of `conditions`, `sweep`, or `constrained_sweep`.
Without any of them, `base` runs once
with its configured number of replicates. Duplicate configurations and labels,
unknown keys, and invalid values are rejected before simulation.

```bash
# Use the JSON file's worker count; an optional --workers overrides it.
python -m src.experiments --config configs/phase1_beta_sweep.json

# Optional explicit destination: it must not already exist.
python -m src.experiments --config configs/phase1_demo.json --output results/experiments/my_run

# Make sets BLAS thread limits and explicitly uses WORKERS (default 4).
make experiment CONFIG=configs/phase1_beta_sweep.json WORKERS=2
```

For parallel runs outside Make, set `OPENBLAS_NUM_THREADS=1`,
`VECLIB_MAXIMUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`
before starting Python to avoid multiplying BLAS threads across processes.

| Simulation setting | Default | Meaning |
| --- | --- | --- |
| `alpha`, `beta` | `0.35`, `0.35` | Independent nonnegative teacher and covariance decay exponents |
| `d` | `32` | Positive integer ambient dimension |
| `r` | `null` | Teacher rank, `1 <= r <= d`; `null` resolves to that condition's `d` |
| `rs` | `8` | Positive integer student width; widths above `d` are allowed |
| `time_max` | `40.0` | Positive maximum GF time |
| `time_grid` | `"log"` | `"linear"`, `"log"`, or `"explicit"`; all start at zero |
| `n_time_points` | `61` | Includes zero; at least 2 for linear, 3 for log |
| `time_start` | `0.02` | First positive log-grid time, less than `time_max` |
| `times` | `null` | Explicit strictly increasing array from `0` to `time_max`; sets the point count |
| `initialization_std` | `"paper"` | Gaussian W entries with std `d**(-0.5)`, or a positive numeric std |
| `bias_initialization` | `"normal"` | `b0 ~ N(0,1)`; `"zero"` sets `b0=0` |
| `seed` | `20261019` | Nonnegative integer master seed |
| `replicates` | `3` | Positive number of random initializations per condition |
| `delta` | `0.05` | Positive bias timescale in `b' = -e/delta` |
| `rtol`, `atol` | `1e-8`, `1e-10` | Positive scalar ODE tolerances |
| `method` | `"RK45"` | `"RK45"`, `"DOP853"`, or small-system `"LSODA"` (at most 2048 state variables) |
| `state_storage` | `"retained"` | `"stream"` discards sampled weights after evaluating risk/bias; no integration restarts |
| `risk_evaluator` | `"auto"` | Guarded low-rank risk; `"blocked"` forces stable residual blocks; `"dense"` uses the original reference |
| `max_step`, `first_step` | `null`, `null` | Optional positive ODE controls; null keeps SciPy's defaults |

For an explicit grid, set `"time_grid": "explicit"`, `"time_max": 10`, and
`"times": [0, 0.01, 0.1, 1, 5, 10]`. The initial state is always at `t=0`.
Extremely small `rtol` values below SciPy's float64 minimum are rejected rather
than silently relaxed. The new interface defaults to Project 3's tight regression
tolerances; all legacy solver defaults and study configurations remain unchanged.

The Python interface is also available:

```python
from src.experiment_config import SimulationConfig
from src.experiments import simulate, run_experiment

raw = simulate(SimulationConfig(alpha=0.5, beta=0.2, d=32, r=12, rs=8,
                                replicates=3, seed=123))
# run_experiment(spec_dict) additionally saves the complete experiment bundle.
```

Use the CLI or an `if __name__ == "__main__":` guard for multiprocessing scripts.
Use one worker for interactive Python sessions; an interactive notebook is outside
Phase 1.

## Constrained spectral sweeps

Start with [configs/constrained_sweep_demo.json](../configs/constrained_sweep_demo.json).
Keep other model/solver settings in `base` and specify the constraint:

```json
"constrained_sweep": {
  "relation": "alpha+beta",
  "c": 0.7,
  "beta_values": [0.1, 0.35, 0.6]
}
```

This produces `(alpha, beta) = (0.6, 0.1), (0.35, 0.35), (0.1, 0.6)`, in
input order, with ordinary float64 rounding. For `alpha + 2*beta = c`, use
`"relation": "alpha+2*beta"`; for example `c=0.7` and beta values `[0.1, 0.2, 0.3]`
give alphas `[0.5, 0.3, 0.1]`. Both modes override `base.alpha` and `base.beta`.
The shared rank, dimension, initialization, seed, replicates, grid and solver
options are validated by the existing configuration code for every condition.

`c` and beta values must be finite and nonnegative. The beta list must be
nonempty and unique, with `beta <= c` or `beta <= c/2`, respectively. Zero alpha,
zero beta and `c=0` are allowed. Negative derived alpha is rejected, never clipped.
Invalid entries reject the whole experiment; no partial sweep is run. Arbitrary
constraint expressions are not evaluated. Condition IDs still depend on the
resolved numerical settings, so explicit conditions using the same resolved values have the same IDs.

```bash
# Validation and complete preview; no solver call or output directory creation.
python -m src.experiments --config configs/constrained_sweep_demo.json --preview

# Run and save through the usual backend.
make experiment CONFIG=configs/constrained_sweep_demo.json WORKERS=1
```

In Streamlit, select **Constrained sweep**. The preview opens automatically and
updates without running the solver. Select **Run Simulation** to execute. Plot
options and downloads continue to use the saved result.

For both CLI and UI runs, `config.json` records the constraint, constant and beta
list; `resolved_config.json` and `conditions.json` contain every derived alpha/beta
pair. Both input and resolved configs can be replayed with the existing CLI.
UI `config.json` expands shared defaults while retaining the constraint recipe.
Raw trajectories, summaries, metadata, diagnostics and figures use the existing
format. Older saved runs without a diagnostics CSV remain loadable.

See [the constrained-sweep verification report](../docs/CONSTRAINED_SWEEPS.md).

## Outputs and reproducibility

Each experiment saves:

- `config.json`: the supplied experiment specification.
- `resolved_config.json`: all defaults and overrides expanded; usable as `--config` for replay.
- `conditions.json`: full settings, stable condition IDs, and correct rank floors.
- `trajectories.csv`: every saved time, risk, bias mismatch, gap to floor, replicate,
  condition ID, model parameters, and initialization seed sequence.
- `summary.csv`: mean risk, sample SD, MCSE, pointwise 95% Student-t interval,
  mean absolute bias mismatch, and gap to the floor, grouped by condition and time.
- `endpoints.csv`: the same statistics at each condition's final saved time.
- `solver_diagnostics.csv`: per-trajectory RHS/Jacobian/LU counts, accepted internal steps, saved points, timings, state storage, and risk fallback counts.
- `metadata.json`: completion/failure status, timing, versions, Git commit/state,
  workers, BLAS thread settings, RNG convention, and plotting conventions.
- `figures/`: overlaid means in linear and log-log scales, each as PNG and PDF.

Condition IDs include **every simulation setting**, so different ranks, tolerances,
initializations, or grids cannot be pooled merely because `alpha` and `beta` match.
Conditions with different time grids are summarized on their own grids, without
interpolation. With one replicate, SD, MCSE and confidence intervals are undefined
and saved as empty CSV fields. Shading is a pointwise interval for the mean,
not a simultaneous band or numerical integration error estimate. Conditions may
be paired, so these separate intervals are not intervals for between-condition differences.

Project 3's `SeedSequence([seed, d, rs, replicate])` and PCG64 generator are preserved.
Equal seed/dimension/width/replicate and initialization settings produce the same
`W0` and `b0` across model conditions. Use different seeds for independent condition
initializations. Changing condition order or worker count does not change draws.
Replicate indices begin at zero; changing the number of replicates preserves the
existing replicate draws. Numerical results may vary slightly across dependency
versions, BLAS implementations, and platforms; each run records its environment.

Log plots omit `t=0`, nonpositive means/floors, and interval sections whose lower
bound is nonpositive. Raw data and summaries are never clipped. A zero rank floor
is visible on the linear plot only.

## Mathematical conventions

For `i=1,...,d`, `Sigma = diag(i**(-beta))`, and `T` has diagonal
`i**(-alpha)` for `i <= r`, zero otherwise. The teacher is
`B = T / ||T Sigma||_F`, with noise-free centered response
`y = x.T B x - tr(Sigma B)` for `x ~ N(0, Sigma)`.

Let `G = W W.T / rs` and `e = b - tr(Sigma G)`. We retain the main-text risk

```text
R(W,b) = ||Sigma^(1/2) (G-B) Sigma^(1/2)||_F^2 + e^2/2,
W' = -rs * grad_W R,        b' = -e/delta.
```

The full student matrix evolves; it is not constrained to be diagonal.
The optimized RHS still uses `W.T @ (Sigma W)` without dense `d x d`
intermediates. Risk evaluation uses a guarded low-rank identity with a stable block fallback near cancellation. The original dense function remains selectable as a reference.

Writing `s_i = i**(-(alpha+beta)) / sqrt(sum_{j=1}^r j**(-2*(alpha+beta)))`
for `i <= r`, the oracle rank-constrained risk floor is
`sum_{i=rs+1}^r s_i**2`, which is zero when `rs >= r`.
This is a representational lower bound with freely optimized bias, not a guarantee
that finite-time GF reaches it. Teacher normalization is recomputed for each rank;
truncating a normalized full-rank teacher would give a different model.

## Preserved Project 3 workflow and scope

The original README is preserved in [docs/PROJECT3_README.md](../docs/PROJECT3_README.md).
Existing targets remain available: `make all`, `make profile`, `make complexity`,
`make benchmark`, `make parallel`, `make stability-check`, and `make test`.
The former single-trajectory demo is now `make demo-project3`.
See [docs/OPTIMIZATION.md](../docs/OPTIMIZATION.md) for the original benchmark report.

Legacy analysis/figure scripts describe their original full-rank study layouts;
use `src.experiments` for new rank-varying comparisons and their summaries.
The new config schema is deliberately separate from the legacy `config.json` schema.
All 25 pre-existing tests remain unchanged; new tests cover configuration errors,
rank-deficient normalization and attainable floors, dense/optimized agreement,
Project 3 runner equivalence, reproducibility, grouping, output artifacts, and replay.
See [docs/PHASE1_REPORT.md](../docs/PHASE1_REPORT.md) for measured validation results.

The integrated toolkit supports the local Streamlit UI. Noncommuting models,
online SGD, notebooks, and automatic scaling-law verification remain outside
scope. It keeps the RK45 default and
existing low-rank optimization. Optional streaming limits weight-output storage;
raw risk/bias trajectories and summaries still stay in memory. Checkpoint/resume
and large-scale orchestration are future work.

## AI assistance

ChatGPT assisted with the original simulation/optimization work. Codex assisted
with the Phase 1 configuration, comparison framework, tests, and documentation.


## Numerical performance

See [the performance report](../docs/PERFORMANCE.md) for derivations, controlled
benchmarks, solver accuracy, memory costs and limitations. RK45 and all existing
tolerance defaults are preserved. To compare methods without editing Python,
use `"sweep": {"parameter": "method", "values": ["RK45", "DOP853"]}`.
Always check both risk and bias errors before choosing a faster method.


For large output grids, set `"state_storage": "stream"` in `base`. This samples
SciPy's adaptive solution and immediately computes risk/bias; it does not restart
the ODE solver. The default remains `"retained"` for the original solve_ivp path.
`"risk_evaluator": "dense"` selects the original risk reference; `"blocked"`
avoids trace cancellation when you expect nearly interpolating trajectories.

```bash
make experiment CONFIG=configs/numerical_comparison.json WORKERS=1
# Inspect solver_diagnostics.csv alongside the usual trajectories and figures.

# Reproduce measured benchmarks in a fresh folder (several minutes).
make benchmark-numerics BENCHMARK_DIR=results/performance/my-benchmark
make report-numerics BENCHMARK_DIR=results/performance/my-benchmark
# Explicitly add DIMENSIONS="256 512 1024 2048" for the full scaling matrix.
```

The benchmark suite uses one BLAS thread, three timing repeats by default,
separate processes for peak RSS, and independently cross-checked tight reference
solutions. The pipeline sub-study includes d=1024 with up to four worker processes;
its summed worker high-water marks exceeded 2 GiB on the measured machine. To
run only smaller components, invoke `python -m scripts.benchmark_numerics --help`
and select a group and dimensions. Runs refuse to overwrite existing JSONL output.
`report-numerics` regenerates CSV/PNG/PDF artifacts and `docs/BENCHMARK_TABLES.md`.

New solver/storage/risk settings participate in condition IDs. Existing JSON
files remain valid; their IDs are recomputed under the expanded schema, while
the random-seed convention stays unchanged. Benchmarks are machine-specific;
read [the full tables](../docs/BENCHMARK_TABLES.md) before extrapolating to a new study.

## Final project integration and demo

The checked scenario is `alpha + beta = 0.7`, beta values `[0.1, 0.35, 0.6]`,
`d=256`, `r=128`, `rs=32`, and `T=80`. It uses three paired initializations,
161 log-grid outputs and unchanged RK45 tolerances. All three rank floors are
approximately `0.095631807356665`. The learning curves differ even though their
representational floors agree.

```bash
make demo-final                    # Saves a standard run visible in the UI picker.
make ui                            # Open a saved run, or enter the scenario and Run.
make test                          # Full UI coverage requires requirements-ui.txt.

# Fresh validation directory: timing repeats, full-size UI checks, saved evidence.
make validate-final VALIDATION_DIR=results/final-validation-recheck
```

[configs/final_project_validation.json](../configs/final_project_validation.json)
contains the complete scenario. `make validate-final` uses three independent
process timing repeats per storage mode with the same three model replicates,
checks the common floor independently, compares all risk/bias samples and solver
work, and runs both modes through Streamlit AppTest. It also records one tighter
RK45 run as a sensitivity check. Use a fresh output directory for each validation.

[The final validation report](../docs/FINAL_PROJECT_VALIDATION.md) gives the exact
results, remaining limitations and a demo rehearsal guide.
[The consolidation plan](../docs/INTEGRATION_PLAN.md) explains PRs #1–#4 and proposes
one reviewed change against main; no merges have been performed in this stage.
`requirements-demo.txt` is an optional exact package snapshot for the Python 3.13
demo environment. A clean installation of it passed all 228 tests on macOS;
the existing flexible CLI/UI requirements remain available.
