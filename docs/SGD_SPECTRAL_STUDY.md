# Paired GF and SGD under a fixed spectral sum

This study extends experimental draft PR #6 on
`feature/experimental-minibatch-sgd`, based on PR #5. The existing GF solver,
SGD updates, initialization, normalization, exact population risk and numerical
defaults are preserved. No branch is merged and the Streamlit interface remains
GF only. The earlier [SGD report](SGD_RESEARCH.md) retains the initial gradient,
noise and convergence checks; this report adds the constrained spectral study.

All 5,184 main SGD runs were finite and below the operational growth threshold
at the saved observations.
Equal spectral sums gave equal capacity floors within each dimension, but
different transient curves. Smaller steps/larger batches improved measured GF
fidelity at fixed time; at a fixed sample budget, the additional progress from
more updates was substantial. The stress grid demonstrates finite growth
preceding numerical failure. These are observations on the specified grid,
not scaling laws or a universal rate-selection rule.

## Questions and design

We compare `(alpha,beta)=(0.6,0.1),(0.35,0.35),(0.1,0.6)` with
`alpha+beta=0.7`. Dimensions are 32, 64 and 128, with teacher rank `r=d/2` and
student width `rs=d/4`. The stored alpha for beta=0.6 is the ordinary binary
floating-point result `0.7-0.6`; the constraint is validated numerically.

There are **32 independent initialization/data replicates per condition**.
Within each dimension and replicate, all methods and spectral conditions start
from identical W0,b0. Initialization uses the existing paper scale `d^(-1/2)`,
normal bias and seed 20261118. The data seed is 90210, observation noise is zero,
and delta stays 0.05. The complete [preset](../configs/sgd_spectral_study.json)
and [expanded conditions](../results/sgd_spectral_study/conditions.json) specify
every setting. This experiment does not retune delta or initialization by beta.

| Protocol | Learning-rate increments h | Batch sizes | Endpoint | Main SGD runs |
|---|---|---|---|---:|
| Fixed GF time | 0.001, 0.002, 0.004 | 32, 128, 512 | t=2 | 2,592 |
| Fixed sample budget | Same | Same | N=65,536 fresh samples | 2,592 |
| Stability stress | 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.16, 0.2 | 1, 8, 32, 128 | 64 updates, inspected also at 8, 16, 32 | 10,368 |

There are 162 main experimental conditions and 5,184 main SGD trajectories.
The matched GF reference needs only one trajectory per dimension/beta/replicate:
288 solves at the union of the saved SGD times. The stress grid is separate from
the main learning comparisons. Repeated checkpoints and threshold variations
reuse each stress path; they are not additional independent trials.

### Keep the two resources distinct

The derivation in [SGD_MODEL.md](SGD_MODEL.md) remains unchanged:
`W -= h*rs*gradient_W`, `b -= h/delta*gradient_b`, so **t=k*h** and **N=k*batch**.
The sample loss is half the squared centered-teacher prediction error. Its
expectation is the existing noise-free population excess risk R plus
`noise_std^2/2`. Here noise is zero, so that offset vanishes.

At fixed t=2, the three rates need 2,000, 1,000 and 500 updates respectively.
The sample costs range from 16,000 to 1,024,000 per trajectory. These results
compare dynamics at a common time, not sample efficiency. Observations are at
21 common times, not 21 SGD steps or 21 internal GF integration steps.

At fixed N=65,536, batches 32, 128 and 512 permit 2,048, 512 and 128 updates.
The corresponding GF times are:

| Batch | h=0.001 | h=0.002 | h=0.004 |
|---:|---:|---:|---:|
|32|2.048|4.096|8.192|
|128|0.512|1.024|2.048|
|512|0.128|0.256|0.512|

Budget observations are at 33 common sample counts, including zero. A smaller
rate or larger batch can reduce discretization/noise effects while allowing
less GF-time progress at a fixed sample budget. GF itself consumes no samples:
its dashed budget-axis curves are drift guides at `t=h*N/batch`, not a claim
that GF has an equivalent sample cost. Integer steps, endpoint budgets and
observation strides must match exactly; the runner rejects silent rounding.

### Pairing and uncertainty

The original seed namespace `SeedSequence([seed,d,rs,replicate])` supplies
initial states. The SGD namespaces separate covariates and observation noise.
Within d, the same underlying standard-normal draws pair beta, rate, batch and
protocol comparisons. Covariates themselves differ across beta because each
model applies its own covariance. Batch size regroups the stream; different
rates share draws by iteration, not by GF time. These paired conditions are
dependent. Dimensions use different seed namespaces and are not paired.

For each condition/time we save the mean, sample standard deviation, Monte Carlo
standard error and **approximate pointwise 95% Student-t interval** across 32 independent
replicates. SGD-minus-GF errors and beta contrasts use differences within each
replicate before computing their intervals. Beta contrasts use beta=0.1 as the
reference. Intervals are not simultaneous confidence bands over time or the
parameter grid, and do not prove a population ordering after multiple searches.

Failures are retained with their step and reason. Finite observations before a
failure remain available, but the last finite point is never substituted for a
planned endpoint. Unconditional means and confidence limits are suppressed if
any planned replicate is missing there; `mean_available` explicitly records the
conditional descriptive mean. Finite large outcomes are not clipped or removed.

## Why the theoretical floors agree

Let `lambda_i=i^(-beta)` and
`B_i=i^(-alpha)/Z_r` for i<=r (zero otherwise), where
`Z_r^2=sum_{i=1}^r i^(-2(alpha+beta))`. The covariance-weighted teacher has
eigenvalues

$$
D_i=\lambda_i B_i=\frac{i^{-0.7}\mathbf1_{i\le r}}
{\left(\sum_{j=1}^r j^{-1.4}\right)^{1/2}}.
$$

Consequently the exact rank-constrained risk floor for width m=rs is

$$
R_{\mathrm{floor}}=
\frac{\sum_{i=m+1}^{r}i^{-1.4}}{\sum_{i=1}^{r}i^{-1.4}},
$$

with an empty numerator interpreted as zero. This uses the teacher rank r in
normalization, not ambient dimension d. We verify the formula against the
existing floor helper, the actual spectrum tail and an explicit rank-m student
evaluated by the original dense population-risk implementation. Its bias is
chosen to make the bias mismatch zero.

| d | r | rs | Common floor for all three beta values |
|---:|---:|---:|---:|
|32|16|8|0.107917863951339|
|64|32|16|0.0778497279927901|
|128|64|32|0.0565572353556115|

The floor checks use rtol=1e-14, atol=1e-15 and also verify teacher energy one
and exactly r nonzero teacher eigenvalues. See [rank_floors.csv](../results/sgd_spectral_study/rank_floors.csv).
Floors agree **within** each dimension, not across these changing ranks/widths.

Equal D does not imply equal dynamics. In whitened weights V=Sigma^(1/2)W,
the existing GF is

$$
V'=-4\Sigma(VV^T/m-D)V+2e\Sigma V.
$$

Sigma still depends on beta. Identical unwhitened W0 also gives different V0.
Thus neither equal initial risk nor identical risk curves follows from the
fixed-sum constraint. We preserve that initialization convention rather than
quietly matching whitened states.

Both population excess risk R and R minus this floor are saved and plotted.
Subtracting a deterministic floor shifts means and confidence limits, without
changing variances or paired SGD-minus-GF errors. At fixed d, beta contrasts in
R and in the gap are identical; they are not two independent findings.

## Main numerical results

The representative curve setting is the middle tested rate/batch,
**h=0.002, batch=128**, selected before analysis. At fixed t=2:

| d | beta | Mean population risk | Mean gap above floor | Pointwise 95% interval for gap |
|---:|---:|---:|---:|---:|
|32|0.10|0.258151|0.150233|[0.143971, 0.156494]|
|32|0.35|0.311689|0.203771|[0.196912, 0.210631]|
|32|0.60|0.359296|0.251379|[0.243646, 0.259111]|
|64|0.10|0.293228|0.215378|[0.210940, 0.219816]|
|64|0.35|0.361516|0.283666|[0.278927, 0.288405]|
|64|0.60|0.423875|0.346025|[0.341001, 0.351049]|
|128|0.10|0.354247|0.297689|[0.293076, 0.302302]|
|128|0.35|0.433117|0.376560|[0.371921, 0.381199]|
|128|0.60|0.497876|0.441319|[0.436704, 0.445935]|

The higher-beta cases have larger endpoint gaps here despite their equal
representational floor. For d=64, paired beta=0.35 minus beta=0.1 risk is
**0.068288 [0.066940, 0.069636]**, and beta=0.6 minus beta=0.1 is
**0.130647 [0.127356, 0.133938]**. The other dimensions' paired intervals also
exclude zero for this representative setting. Those contrasts quantify these
finite-time differences; they do not establish a long-time ordering. Initial
risk differences and the rapidly changing bias are visible early in the curves.

![Matched GF/SGD curves and gaps](../results/sgd_spectral_study/figures/fixed_time_curves_linear.png)

To measure fidelity without cancellation of signed errors, we compute a risk
and bias RMSE over each run's saved grid, then summarize these 32 independent
per-run values. This is an RMS over observed times, not a continuous-path norm.
The table below uses d=64, beta=0.35, fixed t=2 and its 21 common observations.

| h | Batch | Mean risk RMSE | Pointwise 95% interval | Mean bias RMSE |
|---:|---:|---:|---:|---:|
|0.001|32|0.005184|[0.004140, 0.006228]|0.019875|
|0.001|128|0.002309|[0.001825, 0.002793]|0.010307|
|0.001|512|0.001090|[0.000862, 0.001318]|0.005127|
|0.002|32|0.007127|[0.005751, 0.008502]|0.029248|
|0.002|128|0.003419|[0.002735, 0.004103]|0.014677|
|0.002|512|0.001639|[0.001307, 0.001972]|0.007337|
|0.004|32|0.009536|[0.007946, 0.011127]|0.040392|
|0.004|128|0.005217|[0.004148, 0.006286]|0.020384|
|0.004|512|0.002406|[0.001893, 0.002920]|0.010744|

Smaller steps and larger batches reduce these measured discrepancies, with
overlap between some intervals. No monotonicity is claimed for individual paths
or signed endpoint errors. Full results and bias intervals are in
[trajectory_error_summary.csv](../results/sgd_spectral_study/trajectory_error_summary.csv);
the per-replicate data are retained separately. The nine-panel fidelity plots
cover all dimensions and spectra.

![Fixed-time trajectory fidelity](../results/sgd_spectral_study/figures/fixed_time_endpoints_risk_rmse.png)

### Equal samples answer a different question

For the same d=64, beta=0.35 model and N=65,536, the resulting gaps are:

| h | Batch | Actual GF time | Mean gap | Pointwise 95% interval |
|---:|---:|---:|---:|---:|
|0.001|32|2.048|0.278707|[0.274187, 0.283227]|
|0.001|128|0.512|0.700171|[0.684325, 0.716016]|
|0.001|512|0.128|0.840235|[0.834899, 0.845571]|
|0.002|32|4.096|0.156105|[0.153193, 0.159017]|
|0.002|128|1.024|0.447578|[0.437445, 0.457711]|
|0.002|512|0.256|0.806822|[0.798165, 0.815480]|
|0.004|32|8.192|0.074559|[0.073106, 0.076012]|
|0.004|128|2.048|0.278826|[0.274308, 0.283344]|
|0.004|512|0.512|0.700860|[0.685063, 0.716656]|

Here batch 32 / h=0.004 makes much more progress than the smaller-step,
larger-batch settings. Its population risk is about 0.152409, still above the
0.077850 floor. This does not mean increasing h indefinitely improves sample
efficiency; the separate stress study shows the failure of that extrapolation.
Matched GF drift guides explain much of the difference through the changed
horizon. The fixed-budget and fixed-time records share stochastic paths at
common steps; they are not independent replication of the same finding.

![Fixed-budget endpoints and drift guides](../results/sgd_spectral_study/figures/fixed_budget_endpoints_gap_to_floor.png)

## Stability classification

Stress runs save exact population risk after every update. At each checkpoint,
the primary categories are:

- `nonfinite`: a numerical overflow/nonfinite failure was detected by that step
  in the stochastic update or exact-risk observation.
- `exploding_finite`: the run remains finite through the checkpoint, but its
  observed peak risk exceeds `10*max(1,R0)`.
- `stable_observed`: finite and below that operational peak threshold through
  the checkpoint. This means bounded on the inspected window, not accurate,
  converged, or stable indefinitely.

The same paths are reclassified at factors 100 and 1,000 to expose threshold
sensitivity. All 32 planned trials remain in probability denominators.
Marginal 95% Wilson intervals accompany each category count, including zero
and 32 successes; zero observed failures out of 32 still has an upper bound
about 10.7%. These are not simultaneous multinomial intervals.

The transition tables pair each replicate's categories between consecutive
checkpoints and report the conditional denominator as well as counts/intervals.
Peak-based categories are monotone by definition until a nonfinite failure;
this does not establish that a physical trajectory cannot recover after a peak.
Stress comparisons fix update count, so their GF time is 64h and their sample
cost is 64*batch. They must not be interpreted as fixed-time failure probabilities.

The scalar fixed-W mean bias multiplier is `1-h/delta`, giving the necessary
scalar interval `0<h<2*delta=0.1`. It is not a sufficient bound for the coupled
stochastic system. No clipping, retries, adaptive learning rate or early stopping
at the finite-explosion threshold is introduced.

### Observed transitions and threshold sensitivity

These totals describe the deliberately chosen grid. Pooling its heterogeneous,
paired conditions does not produce a universal failure probability.

| Inspected update | Bounded finite | Exploding finite | Nonfinite | Unique paths |
|---:|---:|---:|---:|---:|
|8|5,839|2,903|1,626|10,368|
|16|5,083|795|4,490|10,368|
|32|4,512|366|5,490|10,368|
|64|4,140|128|6,100|10,368|

Of the 2,903 paths classified as exploding finite at step 8, **2,761 became
nonfinite by step 16**, while 142 remained finite with a threshold crossing.
Among the 5,839 initially bounded paths, 653 crossed the finite threshold and
103 became nonfinite by step 16. These counts follow the same paths, rather
than inferring transitions from unpaired marginal counts.

A concrete mixed-outcome condition is d=64, beta=0.35, h=0.02, batch=1:
all 32 are bounded at step 16; at step 32 the counts are 26 bounded, 3 exploding
finite, 3 nonfinite; at step 64 they are **19, 3, 10**. The nonfinite fraction
10/32 is 31.25%, with its marginal Wilson interval available in the saved table.
At h=0.04 and batch=1, all 32 become nonfinite by step 64 despite h<0.1.
At the same d/beta with h=0.08 and batch=32, all 32 remain bounded through 64
updates; h=0.1 gives 32 nonfinite outcomes. These finite-grid observations do
not locate an exact boundary, nor demonstrate safety below one.

At step 64, changing the growth factor from 10 to 100 to 1,000 changes the
exploding-finite counts from **128 to 51 to 38**, while nonfinite stays 6,100.
Thus the finite-growth label is threshold-sensitive even when overflow evidence
is unchanged. Full per-condition counts, Wilson intervals and conditional
transition tables preserve that distinction.

![Early stress outcomes](../results/sgd_spectral_study/figures/stability_counts_step_8.png)

![Later stress outcomes](../results/sgd_spectral_study/figures/stability_counts_step_64.png)

![Category probabilities and uncertainty](../results/sgd_spectral_study/figures/stability_probabilities.png)

## Numerical checks and resource measurements

Default GF remains RK45, rtol=1e-8, atol=1e-10, `auto` risk, retained states.
For replicate zero at each of the nine d/beta combinations, independent RK45
and DOP853 references at rtol=1e-13, atol=1e-15 agree within **9.04e-13 in risk
and 2.51e-11 in bias mismatch** over the full union grid (through t=8.192).
Default RK45 differs from tight DOP853 by at most **2.49e-8 in risk and 3.02e-7
in bias**, well below the measured stochastic discrepancies. This is cross-method
agreement evidence for those nine initializations, not an exact ODE error bound
for all 288 GF trajectories.

An initial reference probe at rtol=1e-11, atol=1e-13 missed the predeclared bias
agreement threshold by a small amount (1.154e-9 discrepancy). Tightening the
reference settings resolved it. The acceptance thresholds and production
defaults were not relaxed. A d=32 regression now exercises the actual union grid.

Every one of the 5,184 finite final SGD states was also evaluated with the
original dense risk implementation. Maximum absolute differences were
**7.78e-16 in risk and 1.34e-15 in bias**. All saved gaps met the floor check.
The 288 production GF solves used 1,064–1,514 RHS evaluations each, or 374,922
in total. Their 144 saved points are observation locations, not adaptive step
counts; accepted steps and nfev are saved separately.

Pilots use three timed 256-update repeats per d/batch in fresh subprocesses,
with one-thread BLAS environment settings and serial execution. Median SGD
microseconds per update and the maximum process high-water RSS across batches:

| d | Batch 32 | Batch 128 | Batch 512 | Pilot peak RSS, MiB |
|---:|---:|---:|---:|---:|
|32|22.6|38.0|98.9|167.5|
|64|28.4|57.8|166.9|168.2|
|128|42.1|96.2|305.9|169.3|

RSS includes Python/library imports, pilot GF solves and repeated calls; it is
not a measurement of SGD arrays alone. Timing min/median/max values are retained
in the CSVs. The pilot projected **392.16 seconds** of main SGD work; the actual
SGD calls took **389.23 seconds**, including 1.84 seconds in saved exact-risk
evaluation. The two main protocols together took **404.55 seconds** including
GF references and output; the stress stage took **20.17 seconds**. No dimensions
above 128 were attempted.

| d | Fixed-time SGD seconds | Fixed-budget SGD seconds |
|---:|---:|---:|
|32|52.28|21.78|
|64|84.48|30.63|
|128|151.39|48.68|

The simulation process peaked at about **167.05 MiB**. A separate saved-data
summary pass took 5.12 seconds and peaked at **460.36 MiB before plotting**:
Pandas materializes raw/comparison/stress tables. Larger studies therefore need
to account for analysis memory as well as simulation memory. No complicated
streaming statistics or new executor is introduced for this modest study.
These are local macOS arm64/Python 3.13 measurements, not laptop-wide guarantees
or asymptotic complexity measurements.

![Pilot and measured runtime](../results/sgd_spectral_study/figures/runtime.png)

## Implementation and verification

The new preset and `scripts/sgd_spectral_study.py` implement the two protocols,
pilot cost gate, independent floor checks, matched GF references, failure-aware
summaries and stability study. `scripts/plot_sgd_spectral.py` renders only saved
tables. `make validate-sgd-spectral` runs the full design; the original demo,
SGD JSON CLI and all GF/UI workflows remain available.

The sole change to the SGD solver is an optional scalar observation callback,
which preserves finite prefixes before a later failure. It receives no weights
or RNG. Bitwise tests verify unchanged updates/results when enabled. The
underlying SGD equations, data generation, seeds, risk evaluator, and all GF
backend files are otherwise unchanged. No dependencies are added.

Verification actually completed:

- Starting experimental suite: **263 passed in 34.11 s**.
- New study suite: **20 passed in 6.54 s**, followed by added assertions for
  per-replicate RMSE and failure-aware RMSE summaries in the same tests.
- Final full suite: **283 passed in 50.34 s**, including existing GF, SGD and
  Streamlit integration tests; no removed tests or relaxed tolerances.
  Two backend integration tests passed again in 1.58 s after standardizing CSV
  line endings; the committed CSV's parsed field strings were unchanged.
- The full preset completed 5,184 main SGD, 288 matched production GF and 10,368
  stress trajectories, plus the pilot and 18 tight reference solves.
- Tests cover exact constraints/budgets, pairing, teacher rank/floors, grouping,
  independent-replicate denominators, interval shifts for floor subtraction,
  finite-prefix classification, threshold sensitivity, missing endpoints,
  failure-aware RMSE, pilot gating and overwrite refusal.
- Plot tests fail if a solver is invoked; figures regenerate from saved data.
  Linear/log-log curves, endpoint/error plots, stress figures and PDFs are saved;
  representative generated figures were visually inspected. After a tick-label
  readability adjustment, the focused plot integration test passed again in
  4.31 s; this change only regenerated figures from saved results.
- Eighteen representative main trajectories (all d/beta pairs and both
  protocols at h=0.002, batch=128, replicate zero) replayed **bitwise exactly**
  in risk, bias and times. All 32 trials in the mixed-outcome stress condition
  above replayed their failure steps and all 384 checkpoint/threshold labels.
  See [verification.json](../results/sgd_spectral_study/verification.json).

Numerical simulations record clean source commit `f2393de`; the subsequent
saved-data analysis and additional fidelity figures record `037d873`. Both are
on the experimental branch. PR #5 and main remain untouched. The earlier
unbiased-gradient, noise, near-zero-risk and replay tests remain in the suite.

## Saved evidence and reproduction

The [evidence directory](../results/sgd_spectral_study/) contains full settings,
condition IDs, initialization hashes, seed sequences, environment/source
metadata, raw compressed scalar trajectories, run diagnostics, pointwise
summaries, endpoints, paired beta contrasts, stability outcomes/transitions,
runtime measurements and PNG/PDF figures. Full weight trajectories are not
retained. Stress trace examples are explicitly selected for illustration
(replicate zero and the first example of a new category/checkpoint); probability
estimates use **every** stress run, not those selected traces.

From the experimental branch, using the existing environment:

```bash
make validate-sgd-spectral SGD_SPECTRAL_DIR=results/spectral-recheck
```

This uses one BLAS thread, benchmarks 256 SGD steps three times per dimension
and main batch size in fresh subprocesses, then checks the projected comparison
cost against the configured 900-second limit. It progresses from d=32 to d=128
before starting the full comparison grid. The projection excludes full-horizon
GF, stress runs, output and analysis. Use a new directory for a new study.

For deliberate staged execution, set the same four BLAS thread environment
variables used by Make, then run `python -m scripts.sgd_spectral_study` with
`--output <directory>` and `--phase pilot`, `comparisons`, `stability`, then
`report`. The report phase reads saved results and never reruns simulations.
It checks matching configurations and completed simulation stages. It can be
repeated after plot changes; simulation stages refuse to overwrite prior runs.

## Scope of inference

This is descriptive, finite-dimensional and finite-horizon evidence for fresh
Gaussian mini-batches, the aligned model, one rank/width ratio, one initialization
scale, delta=0.05 and zero observation noise. It does not establish asymptotic
scaling laws, a critical learning-rate formula, long-time stability, behavior
above d=128 or reproduction of the paper's large-scale SGD results. A finite
run and a pointwise interval do not provide those guarantees. No exponents are
fitted. Selecting the best observed grid setting is not a validated optimizer.

Next studies should keep time and sample budget explicit, repeat promising
settings with new seeds, vary delta/rank/initialization and study longer horizons
after fresh runtime pilots. Noise remains supported and tested by the existing
backend; this grid isolates the noiseless comparison and does not estimate a
noise-dependent boundary. No new HPC backend or SGD UI is included.
