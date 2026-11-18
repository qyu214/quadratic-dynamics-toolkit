# Quadratic Network Learning Dynamics

A configurable simulation toolkit for the STATS 607 Final Project. **Phase 1**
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

## Experimental learning-rate tuner

On `feature/learning-rate-tuner`, tune one Explorer optimizer against the **mean exact population risk after a fixed number of fresh samples**. Install the base requirements, then run the bundled online SGD example.

```bash
python -m pip install -r requirements.txt
make tune-lr
```

The command prints the selected matrix rate and saves a new directory under `results/lr-tuning/`. To run your own configuration or replay a saved search in a new directory, use:

```bash
python -m src.lr_tuner configs/lr_tuner_demo.json --output results/lr-tuning/my-search
python -m src.lr_tuner results/lr-tuning/my-search/config.json --output results/lr-tuning/my-replay
```

Start with the [example settings](configs/lr_tuner_demo.json). Choose an `optimizer.algorithm` of `sgd`, `momentum`, `polar` or `muon`. The searched rate multiplies the raw gradient for SGD, the unnormalized momentum/Nesterov direction for Momentum, and the shape-scaled polar or polynomial direction for Muon. The remaining Explorer parameters stay fixed during a search. Set `bias_lr_ratio` to link the scalar rate to the searched matrix rate, or supply a fixed `optimizer.bias_lr` and omit the ratio. The example uses ordinary SGD with scalar rate $20\eta$ for the manuscript's $\delta=0.05$. Exact update and shape conventions are in the [optimizer specification](docs/OPTIMIZER_DESIGN.md).

Set `sample_budget` to a multiple of `batch_size`. The tuner starts with two endpoints and their geometric midpoint, expands at a boundary, and refines near the best tested rate. Choose the initial and hard limits in each optimizer's units. Per-condition cost is bounded by `(max_candidates + stability_max_extra) × tuning.replicates` training paths and up to three groups of held-out replicates. Use `heldout_neighbors: false` for evaluation of the selected rate alone.

The bundle keeps the submission in `input_config.json` and pins Explorer defaults for replay in `config.json`. Read `selection.json` for the frozen choice, its adjacent rates and the empirical instability bracket. `result.json` adds held-out performance. `candidates.csv` records completion, excursions and numerical failures, pointwise risk intervals and Wilson intervals for event fractions. `paired_neighbors.csv` gives paired risk differences. Each candidate links to its full Explorer bundle. An open interval endpoint, a hard search limit or an observed stability reversal is reported explicitly. A candidate needs a terminal risk from every tuning replicate to receive a risk score. Completed finite excursions count toward that score.

The [SGD pilot and figures](docs/LR_PILOT.md) compare dimension, covariance trace, batch size, sample budget and initialization. The [mathematical note](docs/LR_THEORY.md) derives the rate conversions and candidate scales. The [matched-time experiment](docs/LR_TRACKING.md) quantifies GF tracking error separately from fixed-budget terminal risk.

### Reliable online SGD progress

For the largest rate that still permits progress, see the [256-sample reliability study](docs/SGD_RELIABLE_PROGRESS.md). It separates the one-step conditional drift, the probability of completing training with sustained net improvement, and the rate minimizing terminal risk. The report includes every-step data, independent checks above the first candidate, exact Gaussian moment calculations and reproducible commands. [Conditional expected descent](docs/SGD_CONDITIONAL_DESCENT.md) · [Dimension-dependent sufficient condition](docs/SGD_SPECTRAL_DESCENT.md)

The [pathwise mechanism study](docs/SGD_PATH_MECHANISM.md) follows the same initialization and sample stream across four matrix rates and two bias timescales at dimension 32. It includes every-step risk components, exact conditional descent boundaries, paired uncertainty, and commands to reproduce the figures. The [independent proof audit](docs/SGD_PROOF_AUDIT.md) tracks the constants in the local theorem. The [multi-step analysis](docs/SGD_MULTISTEP_MECHANISM.md) derives a block-risk identity and identifies the remaining hypotheses for reliable progress.

### SGD with exact population centering

The separate centered model predicts $\|W^\top x\|^2/r_s-\operatorname{tr}(\Sigma WW^\top)/r_s$ and trains the weights alone. The module exports a prediction function, the raw sample gradient, the population objective and the GF right-hand side. With an existing batch, take a centered step as follows.

~~~python
from src.centered_sgd import centered_batch_loss_and_gradient

loss, grad_W = centered_batch_loss_and_gradient(W, X, y, lam)
W = W - eta * grad_W
~~~

Set `estimator="oracle_raw"` for the control that holds the population trace fixed during differentiation. Both weight-only models use the same loss at a given weight matrix. The pilot compares them with the existing joint SGD on matched weights and fresh online data. The report includes the feature trajectories, a matched-trace control, uncertainty and the reproduction commands. [Centered SGD pilot](docs/CENTERED_SGD_PILOT.md) · [Mathematical model and GF time units](docs/CENTERED_SGD_MATH.md)

## Experimental Optimizer Explorer

For the exact-centered online SGD stability study, the [mechanism report](docs/CENTERED_DRIFT_MECHANISMS.md) links the one-step derivation, spectral counterexamples, paired GF/SGD trajectories and reproduction commands. Its conditional boundary is a property of the current weights. The pilot measures finite-budget progress separately.

The Streamlit workspace compares SGD, momentum SGD with optional Nesterov, exact-polar Muon and polynomial Muon. Each optimizer supports Trainable Bias, Exact Centering and the advanced Oracle Recentered diagnostic. The new study compares these choices with matched weights and fresh samples. The original optimizer pilot covers dimensions 16, 32 and 64. [Centering study and figures](docs/OPTIMIZER_CENTERING_RESULTS.md) · [Original optimizer pilot](docs/OPTIMIZER_PILOT.md) · [Optimizer conventions](docs/OPTIMIZER_DESIGN.md)

```bash
git switch feature/optimizer-gf-reference
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ui.txt
# Optional for the CPU BF16 PyTorch reference setting
python -m pip install -r requirements-muon.txt
make demo-optimizers
make ui
```

Open the local address printed by Streamlit and choose **Workspace → Optimizer Explorer**. In **Compare optimizers**, select the methods and set a matrix learning rate, bias rule, bias rate and batch size for each. Momentum methods expose the momentum coefficient and Nesterov option. The Muon methods expose shape scaling. Polynomial Muon additionally exposes iteration count, arithmetic precision and a preset using PyTorch matrix defaults with auxiliary scalar Adam. For a controlled comparison keep the scalar update and bias learning rate identical across methods.

Choose **Compare centering modes** to hold one optimizer fixed. Select the trainable random and balanced baselines, Exact Centering, or Oracle Recentered. An optional comma-separated matrix learning-rate grid crosses the selected conditions with every rate. In the other experiment modes, **Centering mode** in the model controls applies the same strategy to every optimizer. The trainable model also supports zero bias initialization.

Choose fixed updates or a fixed number of fresh samples. For sample budgets, each selected batch size must divide the budget exactly. **Run optimizer experiment** saves a new bundle. **Trajectories** displays total risk, feature risk, squared bias mismatch divided by two, signed mismatch, learned scalar bias, floor gap, or time. The two structural modes enforce zero mismatch and have no learned scalar. **Stability** displays outcomes for all planned replicates. **Learning-rate sensitivity** compares planned endpoints while holding the other settings fixed. These views, plot filters and downloads use saved results. Endpoint tables include paired differences. **Parameter sweep** expands a list of values for a chosen hyperparameter.

For a **Population GF reference**, enable the option before running the optimizer experiment. In **Trajectories**, choose population risk, feature risk or risk minus floor. Ordinary SGD has a matched GF time of `step × matrix learning rate / student width`. The trainable-bias reference also matches the scalar SGD rate. Momentum and both Muon variants display their references on a separate GF-time axis. Changing the quantity, horizontal axis, interval visibility or overlay visibility reads the saved run. Open **optimizer_gf_reference/demo** to explore a small paired comparison immediately. To run it again from the CLI, use `python -m src.optimizer_experiments configs/optimizer_gf_reference.json`. [GF fields, clocks and verification](docs/OPTIMIZER_GF_REFERENCE.md)

**Open an optimizer run** lists local experiments and the checked-in studies. Try **optimizer_centering_study/sgd_checkpoint** for a small comparison or **optimizer_centering_study/four_optimizer_comparison** for all four methods. Use **Configuration and downloads** for the settings, trajectory CSVs and complete ZIP, or download the displayed figure. Select **Population gradient flow** to return to the GF workspace.

The CLI uses the same runner. The demo prints its new bundle directory under `results/optimizers/`. To replay a saved run, pass its `resolved_config.json` as the positional argument and choose a fresh output directory.

```bash
python -m src.optimizer_experiments configs/optimizer_demo.json --output results/optimizers/demo-recheck
make test
```

The pilot report includes its separate reproduction command, measured costs and tuning grids. The [validation report](docs/OPTIMIZER_VALIDATION.md) records the installation, reference checks, end-to-end demo and UI checks.

## Quick start

Use Python 3.13 for the validated final-project environment. The Streamlit UI
requires Python 3.11 or newer; the exact tested numerical package versions
require Python 3.12 or newer. Other environments have not been validated here.

```bash
git clone https://github.com/qyu214/quadratic-dynamics-toolkit.git
cd quadratic-dynamics-toolkit
git switch feature/final-project-validation
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ui.txt
make test
make demo
```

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
See [docs/STREAMLIT_REPORT.md](docs/STREAMLIT_REPORT.md) for exactly what was verified.

## Configure an experiment

Edit a copy of [configs/phase1_demo.json](configs/phase1_demo.json). `base` sets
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

Start with [configs/constrained_sweep_demo.json](configs/constrained_sweep_demo.json).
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

See [the constrained-sweep verification report](docs/CONSTRAINED_SWEEPS.md).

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

The original README is preserved in [docs/PROJECT3_README.md](docs/PROJECT3_README.md).
Existing targets remain available: `make all`, `make profile`, `make complexity`,
`make benchmark`, `make parallel`, `make stability-check`, and `make test`.
The former single-trajectory demo is now `make demo-project3`.
See [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md) for the original benchmark report.

Legacy analysis/figure scripts describe their original full-rank study layouts;
use `src.experiments` for new rank-varying comparisons and their summaries.
The new config schema is deliberately separate from the legacy `config.json` schema.
All 25 pre-existing tests remain unchanged; new tests cover configuration errors,
rank-deficient normalization and attainable floors, dense/optimized agreement,
Project 3 runner equivalence, reproducibility, grouping, output artifacts, and replay.
See [docs/PHASE1_REPORT.md](docs/PHASE1_REPORT.md) for measured validation results.

The validated GF workflow supports the local Streamlit UI. This experimental
branch adds a separate mini-batch SGD CLI described below. Noncommuting models,
notebooks, and automatic scaling-law verification remain outside scope.
The GF workflow keeps the RK45 default and
existing low-rank optimization. Optional streaming limits weight-output storage;
raw risk/bias trajectories and summaries still stay in memory. Checkpoint/resume
and large-scale orchestration are future work.

## AI assistance

ChatGPT assisted with the original simulation/optimization work. Codex assisted
with the Phase 1 configuration, comparison framework, tests, and documentation.


## Numerical performance

See [the performance report](docs/PERFORMANCE.md) for derivations, controlled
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
read [the full tables](docs/BENCHMARK_TABLES.md) before extrapolating to a new study.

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

[configs/final_project_validation.json](configs/final_project_validation.json)
contains the complete scenario. `make validate-final` uses three independent
process timing repeats per storage mode with the same three model replicates,
checks the common floor independently, compares all risk/bias samples and solver
work, and runs both modes through Streamlit AppTest. It also records one tighter
RK45 run as a sensitivity check. Use a fresh output directory for each validation.

[The final validation report](docs/FINAL_PROJECT_VALIDATION.md) gives the exact
results, remaining limitations and a demo rehearsal guide.
[The consolidation plan](docs/INTEGRATION_PLAN.md) explains PRs #1–#4 and proposes
one reviewed change against main; no merges have been performed in this stage.
`requirements-demo.txt` is an optional exact package snapshot for the Python 3.13
demo environment. A clean installation of it passed all 228 tests on macOS;
the existing flexible CLI/UI requirements remain available.

## Optional experimental mini-batch SGD

Use `feature/experimental-minibatch-sgd` in a separate checkout/worktree. It is
based on `feature/final-project-validation` (PR #5); the validated branch and its
Streamlit application are unchanged. This is a small-system research extension,
checked at d=16–128, not a reproduction of the paper's large SGD runs.
It needs no new dependencies beyond the existing requirements.

```bash
make demo-sgd
python -m src.sgd_experiments --config configs/sgd_demo.json --preview
python -m src.sgd_experiments --config configs/sgd_demo.json --output results/sgd/my-run
make validate-sgd SGD_VALIDATION_DIR=results/my-sgd-validation
```

The demo compares GF and three SGD rates at d=16, r=12, rs=4, T=2 with three
paired initializations. It saves overlaid linear/log-log PNG/PDF figures, raw
trajectories, paired SGD-minus-GF errors, summaries, diagnostics and complete
reproducibility metadata. Output directories must be new. `make demo-sgd` selects
a timestamped directory under `results/sgd/`; this separate schema is not loaded
by the GF UI's saved-run picker.

Configuration has `study_id`, `model`, and an `sgd` array. `model` accepts the
existing spectrum, rank, initialization, seed/replicate and GF solver settings.
Times derive from SGD steps; do not specify the GF time-grid fields in `model`.
For example:

```json
{
  "study_id": "sgd_noise_comparison",
  "model": {"d": 32, "r": 16, "rs": 8, "alpha": 0.35, "beta": 0.35,
            "seed": 20261118, "replicates": 4},
  "sgd": [
    {"label": "No noise", "learning_rate": 0.001, "batch_size": 128,
     "steps": 2000, "seed": 90210, "noise_std": 0, "save_every": 40},
    {"label": "Noise std 0.5", "learning_rate": 0.001, "batch_size": 128,
     "steps": 2000, "seed": 90210, "noise_std": 0.5, "save_every": 40}
  ]
}
```

`learning_rate=h` is a GF-time increment: the actual weight update multiplies
the sample gradient by `h*rs`, and the bias update by `h/delta`. Thus step k is
compared with GF at **t=k*h**. All conditions in this single-model runner must
share `steps*learning_rate`; the spectral study below has a separate budget mode.
The half-squared sample loss and these two rates are derived in
[SGD_MODEL.md](docs/SGD_MODEL.md). Batch size affects sampling variance and sample
cost; it does not add another factor to the time axis.

`model.seed` selects the unchanged initialization stream; each SGD `seed` selects
independent covariate/noise streams. `noise_std` is the standard deviation of
fresh Gaussian observation noise. `population_risk` stays the exact noise-free
excess risk, while `expected_noisy_loss` adds `noise_std**2/2`. GF is the common
noise-free population-drift reference. Changing `save_every` preserves the SGD
updates and RNG sequence; both endpoints are always saved.

The initial experimental settings are h=0.001, batch size 128, 2000 steps and
delta=0.05. They were finite in the small checks, not established as universally
stable. Inspect both risk and bias, compare smaller h, and increase batch size
when needed. The solver records nonfinite failures without clipping or retrying;
a finite trajectory can still be inaccurate or exploding. Failed experiments
retain configuration and failure metadata, but do not provide checkpoint/resume.

[The SGD research report](docs/SGD_RESEARCH.md) contains the measured gradient,
reproducibility, convergence, noise, dimension and stability results and their
limitations. Validation results are saved in `results/sgd_validation/`.

### Fixed-sum spectral research study

The follow-up [research report](docs/SGD_SPECTRAL_STUDY.md) compares
`alpha+beta=0.7`, beta `[0.1,0.35,0.6]`, d=32/64/128, r=d/2 and rs=d/4.
It uses 32 independent replicates with matched GF/SGD initial states, three
rates and three batch sizes. Fixed GF time and fixed sample budgets are separate
protocols. Both exact population excess risk and risk minus the rank floor are
saved, with paired errors, confidence intervals and runtime measurements.

```bash
# A new output directory is required. Pilots run before the full grid.
make validate-sgd-spectral SGD_SPECTRAL_DIR=results/spectral-recheck

# Recompute statistics/figures from a completed study; no simulations run.
python -m scripts.sgd_spectral_study --phase report \
  --config results/spectral-recheck/config.json --output results/spectral-recheck
```

The [preset](configs/sgd_spectral_study.json) took about seven minutes for
comparison/stress simulations here, plus pilots, analysis and figures. Make
limits BLAS threads to one. For a modified study, copy the JSON and use
`python -m scripts.sgd_spectral_study --config <copy> --output <new-directory>`
with the same thread settings. `--phase pilot` allows inspecting cost estimates
first; `comparisons`, `stability` and `report` then run the remaining stages.
A matching pilot below the configured cost limit is required before simulations.

The stress study distinguishes bounded finite, exploding finite and nonfinite
outcomes at several update checkpoints, with threshold sensitivity and Wilson
intervals. It retains failures in denominators and preserves finite prefixes.
Its horizons vary with h because it fixes update count. “Bounded finite” is an
operational window-specific label, not a long-time stability guarantee.

[Saved evidence and PNG/PDF figures](results/sgd_spectral_study/) include complete
settings, seeds/source versions, raw trajectories, endpoints, per-run fidelity
statistics and paired contrasts. The report explains why better GF fidelity at
fixed time need not give lower risk at fixed sample cost. No scaling laws are
fitted. This work stays in experimental draft PR #6; no SGD UI or merge into
the validated GF branch is included.
