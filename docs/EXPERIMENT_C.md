# Learning rate at a fixed sample budget

The main SGD experiment asks how the constant learning rate changes final
population risk when the model and total sample count are fixed. It uses
`d=64`, teacher rank `r=32`, student width `rs=16`, `alpha=beta=0.35`, batch size
128, zero observation noise, and `N=65,536`: 512 updates for every completed
trajectory. The exact rank-constrained risk floor is 0.077849728.

## Design

The main grid contains 18 rates, each evaluated on 32 independent replicates:

```text
0.001, 0.002, 0.004, 0.008, 0.0125, 0.02, 0.03, 0.04, 0.045,
0.05, 0.055, 0.06, 0.065, 0.07, 0.075, 0.08, 0.09, 0.1
```

Within the main experiment, rates share the same initial state and Gaussian
sample stream for each replicate. The smallest mean final risk among complete
32-run cohorts selects the rate. Independent validation evaluates eight rates,
`0.03, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07`, with 32 fresh replicates
per rate and the same pairing across rates. This validation grid was specified
in the configuration before the experiment. A predeclared rule would add the
main winner and its adjacent grid rates if needed; no additions were needed.
The selected rate and validation grid were frozen before validation ran.

The rate `h` follows [SGD_MODEL.md](SGD_MODEL.md):
`W <- W - h*rs*grad_W` and `b <- b - (h/delta)*grad_b`, with `delta=0.05`.
Thus `h` is an increment of matched gradient-flow time, rather than the raw
weight learning rate. Each batch gradient averages the half-squared sample
loss. Reported risk is the exact noise-free Gaussian population risk, rather
than an estimate from the final batch. Initial weight entries have standard
deviation `1/sqrt(d)` and the independent initial bias is standard normal.

Every update is checked. Nonfinite trajectories stop with their failure step,
reason and finite prefix retained. A finite path whose peak risk exceeds ten
times `max(1, initial risk)` is labeled `exploding_finite`; its final risk stays
in the mean. An incomplete cohort receives no finite mean or selection score.
There is no clipping, retrying, or averaging only surviving runs. These labels
describe numerical behavior over the observed horizon, not mathematical
stability guarantees.

## Results

| h | Main mean risk | Validation mean risk | Validation pointwise 95% t interval |
|---:|---:|---:|---:|
| 0.040 | 0.098518 | 0.100049 | [0.098936, 0.101162] |
| 0.045 | 0.096245 | 0.097822 | [0.096600, 0.099043] |
| 0.050 | 0.095173 | 0.096800 | [0.095338, 0.098261] |
| 0.055 | 0.095129 | 0.096765 | [0.094811, 0.098720] |
| 0.060 | 0.096370 | 0.098104 | [0.095197, 0.101011] |
| 0.065 | 0.100809 | 0.104195 | [0.098907, 0.109484] |
| 0.070 | 0.177142 | 0.214530 | [0.170174, 0.258885] |

Final risk decreases from 0.786454 at `h=0.001` to its lowest main-grid mean
at `h=0.055`. The low-risk region is around 0.05–0.06. The selected rate's
independent validation mean is 0.096765, or 0.018916 above the rank floor.
However, the difference between 0.05 and 0.055 is not resolved by these data:
the paired validation mean of `risk(0.05) - risk(0.055)` is 0.000034,
with interval [-0.000641, 0.000710]. For 0.06 versus 0.055 the difference is
0.001338 [0.000199, 0.002478]. These are pointwise paired t intervals, without
multiple-comparison adjustment. The result supports a useful low-risk region,
not a precise theoretical optimum.

The curve rises sharply at larger rates. Main mean risk reaches 1.055055 at
`h=0.075` and 3.348573 at `h=0.09`. At 0.09, five of 32 runs have finite
explosive excursions and remain in that mean. At `h=0.1`, all 32 runs become
nonfinite before exhausting the budget; no finite terminal mean is reported.
All 256 validation paths remain finite and below the excursion threshold.

![Full learning-rate curve, low-risk region and numerical outcomes](../results/fixed_budget_primary_20261211/learning_rate_curve.png)

There are 576 main and 256 validation trajectories, plus two separate timing
probes. The 32 paired replicate groups in each split are the independent
statistical units; saved time points and different rates within a group are
not additional independent replicates. At fixed sample count, increasing `h`
also increases matched gradient-flow time, while changing stochastic and
numerical effects. This experiment measures their combined finite-budget
tradeoff for one model, not an asymptotic law.

## Reproduction and evidence

After installing the README dependencies, use a fresh output directory:

```bash
make experiment-c SGD_PRIMARY_DIR=results/my-fixed-budget-study
```

The target uses `configs/fixed_budget_primary.json` and
`scripts/fixed_budget_primary.py`. It runs a two-path timing probe before the
main grid. A small runtime check is separate from the scientific replicates.

The complete evidence is in `results/fixed_budget_primary_20261211/`:
`config.json` and `metadata.json` record settings and environment;
`main_summary.csv`, `summary.csv` and `paired_validation.csv` contain the
statistics; `frozen_selection.json` records the selection made before
validation. `endpoints.csv` and `executions.csv` include every run, including
failures. The archive keeps one combined table of each kind. Per-rate
compressed scalar trajectories are under `main/` and
`validation/`; Gaussian covariate matrices are regenerated from seeds rather
than stored. `learning_rate_curve.png` and `.pdf` show the full grid through
0.1, the low-risk region and numerical outcomes. `verification.json` checks
the complete file list, replicate IDs, saved steps, pairing, failure prefixes
and all 800 finite endpoints against the raw trajectories.

Main initialization/data seed roots are 2026121121/2026121122; validation
roots are 2026121123/2026121124. Derived seed sequences and initial-state
hashes are stored per run. The metadata records software versions, thread
settings, source hashes and execution times. The execution-time shared helper
is preserved under `execution_sources/`; its hash matches the recorded run.
The current runner also verifies every scheduled checkpoint and avoids saving
a checkpoint twice when a later update fails.
The tests in
`tests/test_fixed_budget_primary.py` and `tests/test_fixed_budget_sweep.py`
cover the selection protocol, seed separation, budgets and failure handling.

