# Constrained spectral sweeps

## Behavior

The backend accepts one of `conditions`, `sweep`, or `constrained_sweep`.
The constrained form is:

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
beta, and the CLI preview shows both exponents and all inherited settings.
The ordinary `SimulationConfig` validator checks every resulting condition.
Both exponents in shared settings are overridden; other settings are inherited.

The constant and betas must be finite, nonnegative numbers. Lists must be
nonempty with no duplicate beta values. Values producing negative alpha are
rejected; alpha is never clipped. Zero-valued exponents and c=0 are valid.
Only the two named relations are supported; arbitrary expressions are not parsed.
Arithmetic remains float64, so JSON can show values such as
`0.09999999999999998` for `0.7 - 0.6`. Condition IDs use the exact resolved values,
as before; use resolved configs when exact reproduction matters.

## Reproducibility

`config.json` retains the constraint recipe. `resolved_config.json` contains
ordinary explicit conditions, and `conditions.json` includes rank floors and
condition IDs. Both configurations replay through the experiment runner.
`solver_diagnostics.csv` records numerical work for each trajectory.

The recipe resolves into ordinary experiment conditions before simulation.
Seeds, grouping, numerical integration and risk floors use those resolved
conditions in the same way as an explicitly specified experiment.

## Commands

```bash
python -m src.experiments --config configs/constrained_sweep_demo.json --preview
make experiment CONFIG=configs/constrained_sweep_demo.json WORKERS=1
make test
```

`--preview` also works for the existing experiment modes; it validates settings
and prints resolved JSON without simulating or creating an output directory.

## Verification

The tests cover:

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

The actual CLI example produced three conditions, six trajectories, 246 raw
rows, six diagnostics rows and four PNG/PDF figure files. Its saved resolved
configuration exactly matched the CLI preview. Metadata status was complete.
The teacher rank in this demo is r=8<d=16.
