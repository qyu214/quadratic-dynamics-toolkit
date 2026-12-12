# Gradient-flow experiments for the final project

The final study uses the existing population gradient-flow equations and low-rank
solver. It expands the anisotropy comparison to 32 initializations and adds a
width comparison with the same teacher rank. It does not change the quick demo.

## Design and reuse

Both experiments use d=256, teacher rank r=128, time 0 through 80, 161 saved
times, delta=0.05, RK45, rtol=1e-8 and atol=1e-10. Experiment A fixes student
width at 32 and alpha+beta=0.7, with beta=0.1, 0.35 and 0.6. Experiment B fixes
alpha=beta=0.35 and uses widths 8, 16, 32 and 64. Each condition has 32
independent initialization replicates. The width-32, beta-0.35 condition is
shared, so the study contains 192 unique trajectories, not 224 independent runs.

I retained the existing seed convention:
`SeedSequence([20261019, 256, student_width, replicate])`, with replicates 0--31.
At fixed width, the same W0 and b0 are used across beta. The paired comparisons
in `paired_anisotropy_contrasts.csv` use the 32 within-seed differences. Widths
use different random seeds and are **not** treated as paired. The 161 saved
time points are observations along a trajectory, not statistical replicates.

Weights are initialized independently as N(0,1/d), and b0 is N(0,1). The
student matrix is WW^T/rs. Thus E[WW^T/rs]=I/d for every width: widening the
student does not increase its expected initial matrix scale. The observed mean
traces of WW^T/rs are 0.9974, 0.9955, 1.0017 and 1.0027 at widths 8, 16, 32
and 64. The variance of the random initial matrix still changes with width;
equal expected scale does not make the initial states identical. The GF time
convention, W'=-rs grad_W R and b'=-grad_b R/delta, is unchanged across widths.

The earlier `results/final_project_validation/retained-0` contains the first
three seeds of Experiment A, so its nine trajectories were reused. Repeated
retained/stream runs in that validation directory are timing repeats of the
same seeds, not additional statistical evidence. Before reuse, beta=0.1,
replicate 0 was rerun and agreed exactly in the saved population risks
(maximum absolute difference 0). The replay check and SHA-256 digest are in
`results/final_gradient_flow_pilot/historical_replay_check.json`.

The older `STATS607_d256_width_exploratory.zip` and `results/width256` have
widths 32, 64 and 128, teacher rank r=d=256, and only five seeds. They remain
useful historical results, but they are not the requested r=128 comparison.
No equivalent completed width-8/16/32/64 study was found in the inspected
historical material.

A pilot ran replicate 3 of all six unique conditions. Each full-horizon solve
took about 0.12--0.45 seconds, so 32 seeds were practical. The remaining 177
trajectories took 44.88 seconds through saving raw results, before summaries
and plots, on the recorded Mac environment. In total, this update computed 183 new trajectories (six in
the pilot and 177 in the main run) and reused nine historical trajectories.
All 192 succeeded; `failures.json` is empty. The runner records failures and
refuses to produce a complete-case scientific summary if any occur.

## Results

Population risk is decomposed into the exact rank-constrained approximation
floor and the nonnegative gap above it. The gap is finite-time optimization
error, including the bias mismatch; the floor is an oracle lower bound and
does not assume that the flow reaches it. Values below are at time 80.

| Experiment A: beta | Mean risk | Rank floor | Mean gap | 95% CI for mean gap |
|---:|---:|---:|---:|---:|
| 0.10 | 0.096577 | 0.095632 | 0.000945 | [0.000873, 0.001016] |
| 0.35 | 0.099720 | 0.095632 | 0.004089 | [0.003944, 0.004233] |
| 0.60 | 0.118279 | 0.095632 | 0.022648 | [0.022264, 0.023031] |

The approximation floor is the same because the normalized teacher spectrum
after covariance weighting depends on alpha+beta. The larger residual gaps
at larger beta therefore reflect different dynamics, rather than a different
rank floor. The paired mean risk difference between beta=0.6 and beta=0.1 is
0.021703, with a 95% t interval [0.021318, 0.022088]. This comparison changes
both covariance and teacher exponents under the stated constraint; it is not
an experiment varying covariance while holding the teacher matrix fixed.

| Experiment B: width | Mean risk | Rank floor | Mean gap | 95% CI for mean gap |
|---:|---:|---:|---:|---:|
| 8 | 0.256410 | 0.256036 | 0.000374 | [0.000113, 0.000635] |
| 16 | 0.167335 | 0.166037 | 0.001299 | [0.001058, 0.001539] |
| 32 | 0.099720 | 0.095632 | 0.004089 | [0.003944, 0.004233] |
| 64 | 0.051941 | 0.041417 | 0.010524 | [0.010386, 0.010662] |

Wider students have lower total risk at time 80, mainly because their
approximation floor is lower. Their remaining optimization gap is larger:
a narrow model is closer to its own, higher floor. Total risk alone would
miss this distinction. These results concern the chosen finite horizon and
normalization; they do not establish a width scaling law or a universal
ordering of convergence rates.

All intervals are pointwise Student-t intervals for means over initializations.
They do not account for changing the model family or selecting a time after
looking at the curves, and they are not simultaneous confidence bands.
Within each condition, the teacher and population distribution are fixed.
The intervals measure initialization variability, not sampling uncertainty
from a finite training set.

## Files and reproduction

The complete configuration is `configs/final_gradient_flow.json`. Raw risks,
bias mismatches and gaps are in `results/final_gradient_flow/trajectories.csv`;
`summary.csv` and `endpoints.csv` contain means, SDs, Monte Carlo standard
errors and intervals. `initializations.csv` records weight hashes, bias draws
and normalized weight traces. `solver_diagnostics.csv` records solver work and
whether each trajectory came from a previous run. `metadata.json` records the
environment, thread settings, source hashes and code hashes. `validation.json`
checks unique seed/time counts, finite values, rank bounds and beta pairing.
The exact runner evaluated for this run is preserved as `executed_runner.py`;
`runner_provenance.json` explains subsequent input-validation-only changes.

To recompute all 192 trajectories in a new directory, after installing the
README dependencies:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.final_gradient_flow \
  --config configs/final_gradient_flow.json \
  --output results/reproduced_gradient_flow
```

The output directory must not already exist. To reconstruct the actual mixed
reuse/new run, use a different new output directory and additionally pass:

```bash
--reuse results/final_project_validation/retained-0 \
--reuse results/final_gradient_flow_pilot
```

Reuse checks model parameters, seeds, numerical settings, time grids and rank
floors. The reused pilot seeds were chosen for timing before the full study,
not selected for favorable results. The report figure is
`results/final_gradient_flow/figures/report_gradient_flow.png`; separate risk
and gap figures for both experiments are also provided. These can be viewed
without rerunning the formal experiments.
