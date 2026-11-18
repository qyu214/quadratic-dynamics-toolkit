# Constrained spectral sweeps

Development branch: `feature/constrained-parameter-sweeps`. This branch combines
the existing performance backend (`04197fe`) and Streamlit UI (`465f9ce`) on an
isolated worktree. Neither parent feature branch nor main was modified.

## Behavior

The backend accepts one of `conditions`, `sweep`, or `constrained_sweep`.
The new form is:

```json
{
  "study_id": "spectral_comparison",
  "base": {"d": 16, "r": 8, "rs": 4, "replicates": 2},
  "constrained_sweep": {
    "relation": "alpha+beta",
    "c": 0.7,
    "beta_values": [0.1, 0.35, 0.6]
  }
}
```

For each beta, alpha is `c - beta`. The optional relation `alpha+2*beta`
uses `c - 2*beta`. The order of beta values is preserved. Generated labels show
beta, and the preview shows both exponents and all inherited settings.
The ordinary `SimulationConfig` validator checks every resulting condition.
Both exponents in shared settings are overridden; other settings are inherited.

The constant and betas must be finite, nonnegative numbers. Lists must be
nonempty with no duplicate beta values. Values producing negative alpha are
rejected; alpha is never clipped. Zero-valued exponents and c=0 are valid.
Only the two named relations are supported; arbitrary expressions are not parsed.
Arithmetic remains float64, so JSON can show values such as
`0.09999999999999998` for `0.7 - 0.6`. Condition IDs use the exact resolved values,
as before; use resolved configs when exact reproduction matters.

## UI and reproducibility

Select **Constrained sweep**, then the relation, constant c, and beta list.
The resolved preview opens automatically. Shared alpha/beta inputs are disabled
in this mode and enabled again in the other modes. Invalid inputs display an
error and disable **Run Simulation**. Changing inputs or plotting options does
not invoke the solver. Existing single, ordinary sweep, custom-table, saved-run,
plotting, download and workload-warning behavior remains available.

`config.json` retains the constraint recipe. `resolved_config.json` contains
ordinary explicit conditions, and `conditions.json` includes rank floors and
condition IDs. Both configurations replay through the existing runner. The UI
uses the same saving path as CLI experiments. Its complete ZIP also includes
the existing performance backend's `solver_diagnostics.csv` when present;
older saved runs without that file remain supported.

The recipe is experiment provenance, not a new simulation parameter. It does
not affect seeds, condition IDs, grouping, numerical integration or risk floors.
The GF equations, solver, tolerances, normalization, initialization, risk
evaluation, and optimized RHS source files are unchanged from the performance
branch. The existing UI plotting code was brought in from its original branch.

## Commands

```bash
make ui
python -m src.experiments --config configs/constrained_sweep_demo.json --preview
make experiment CONFIG=configs/constrained_sweep_demo.json WORKERS=1
make test
```

`--preview` also works for the existing experiment modes; it validates settings
and prints resolved JSON without simulating or creating an output directory.

## Verification

The combined backend/UI baseline passed **172 tests** before adding constraints.
The completed implementation passed **217 tests in 27.05 seconds**, including
all existing test cases. The 45 added cases cover:

- Both relations, ordered generation, zero alpha/beta/c, decimal constants,
  and large finite constants.
- Invalid relations, malformed schemas, negative/nonfinite/non-numeric inputs,
  empty and duplicate lists, out-of-range betas, conflicting experiment modes,
  and invalid inherited model parameters.
- Exact numerical agreement with equivalent explicit-condition experiments
  using the same resolved values, including DOP853 and streaming settings.
- Input-recipe and resolved-config replay, serial/parallel reproducibility,
  saved condition grouping, complete ZIP contents and saved-run loading.
- A CLI preview that cannot call the runner, and rejection of invalid previews.
- Real Streamlit AppTest previews and small GF runs for both relations;
  changing c, plotting risk minus floor, and switching to log-log axes do not
  trigger another simulation. Invalid constrained controls disable Run.

The actual CLI example produced three conditions, six trajectories, 246 raw
rows, six diagnostics rows and four PNG/PDF figure files. Its saved resolved
configuration exactly matched the CLI preview. Metadata status was complete.
The teacher rank in this demo is r=8<d=16. Source diffs confirm no changes to
`methods.py`, `methods_optimized.py`, `dgps.py`, or `risk.py` relative to the
performance branch.

UI verification uses Streamlit's AppTest; it is not a manual browser usability
study. No new performance claims or high-dimensional benchmarks were needed:
the feature constructs existing experiment conditions before invoking the same
backend. The earlier performance benchmark results remain available separately.
