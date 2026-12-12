# Experimental mini-batch SGD: research report

This report records the initial d=16–64 validation. The subsequent
[fixed-sum spectral study](SGD_SPECTRAL_STUDY.md) extends the numerical evidence
to d=128, 32 replicates, separate time/sample budgets and stability transitions.
The original results below are retained as measured.

This extension implements reproducible fresh-mini-batch SGD for the repository's
existing Gaussian quadratic teacher/student model. It is isolated on
`feature/experimental-minibatch-sgd`, based directly on PR #5 commit `0cbb423`,
in a separate Git worktree. The validated GF branch, original Project 3 code,
GF equations, normalization, defaults, solver implementation and Streamlit app
were not changed. No merge was performed.

The main finding is that small-step SGD tracks matched-initialization GF in the
tested d=16–64 cases. Smaller rates and larger batches reduce the measured
trajectory discrepancy. Large rates can produce both explicit overflow failures
and finite but scientifically unusable trajectories. The implementation remains
experimental; these results do not establish long-time or large-d stability.

## Mathematical match and implementation

[SGD_MODEL.md](SGD_MODEL.md) derives the complete identities. With
`f(x)=||W.T x||^2/rs-b`, centered quadratic teacher response y and independent
Gaussian noise of standard deviation sigma, the sample loss is

$$
\ell=\tfrac12(f(x)-y)^2,\quad
\mathbb E\ell=R(W,b)+\sigma^2/2,
\quad \nabla_W\ell=\tfrac{2}{r_s}(f-y)x(x^TW),\quad
\partial_b\ell=-(f-y).
$$

The mini-batch mean gradient is unbiased for the existing population gradient,
including rank-deficient teachers. Updates are `W -= h*rs*grad_W` and
`b -= h/delta*grad_b`, with both gradients evaluated before either update.
The justified comparison time is **t=k*h**. Batch size does not introduce a
second scaling factor. The current default delta=0.05 is preserved.

| File | Purpose |
|---|---|
| [src/sgd.py](../src/sgd.py) | Validated SGD settings, sample loss/gradients, independent data/noise streams, selective scalar observations and nonfinite failure reporting |
| [src/sgd_experiments.py](../src/sgd_experiments.py) | Separate JSON/Python/CLI comparison runner, matched initialization, original GF call, reproducible bundles, reused summaries/plots |
| [scripts/validate_sgd.py](../scripts/validate_sgd.py) | Controlled small numerical studies, reference cross-check, statistics and figures |
| [configs/sgd_demo.json](../configs/sgd_demo.json) | Minimal three-rate demonstration |
| [tests/test_sgd.py](../tests/test_sgd.py) | 22 mathematical, stochastic-process, validation and stability cases |
| [tests/test_sgd_experiments.py](../tests/test_sgd_experiments.py) | 13 integration, pairing, replay, grouping and failure-artifact cases |

The existing model, initialization, optimized GF RHS/solver, exact risk with its
cancellation fallback, rank floor, summaries and figure builder are imported
without edits. The changes to existing files are limited to README instructions,
new Make targets, and ignoring timestamped SGD output directories. No dependency
was added. The SGD loop costs O(batch_size*d*rs) arithmetic per update and keeps
current weights/batches plus saved scalar observations, not an entire weight path.

## Protocol and reproducibility

All numerical studies use alpha=beta=0.35, the original paper initialization
scale d^(-1/2), normal initial bias, delta=0.05 and master initialization seed
20261118. Stochastic trajectories use batch seed 90210. The exact seed namespaces
and environment are saved in each bundle's metadata. Timing uses one BLAS thread
and serial execution. No distributed/parallel SGD backend was introduced.

| Study | Dimensions and width | Other settings |
|---|---|---|
| Gradient expectations | d=16,32,64; r=d/2 and d; rs=d/4 | sigma=0,0.5; 256 independent batches of 512 for each case |
| Learning rate | d=16,r=8,rs=4 | h=0.004,0.002,0.001,0.0005,0.00025; batch=128; T=1; 16 replicates |
| Deterministic population Euler | Same learning-rate model | First three matched initializations; no sample noise |
| Batch size/noise | d=32,r=16,rs=8 | batch=16,64,256; sigma=0,0.5; h=0.001; T=2; 8 replicates |
| Dimension checks | d=16,32,64; r=d/2; rs=d/4 | h=0.001; batch=128; T=2; 4 replicates |
| Stability stress | d=16,r=8,rs=4 | h=0.001,0.01,0.05,0.1,0.2; batch=1,32,128; T=2; 4 replicates |

Learning-rate errors are evaluated at 26 common saved times, 0,0.04,...,1.
Other studies save 0,0.04,...,2 when the step permits, otherwise every step.
These are observation counts, not SGD update counts or GF adaptive step counts.
For example, at T=1, h=0.00025 requires 4,000 updates and 512,000 samples per
replicate, versus 250 updates and 32,000 samples at h=0.004. Thus smaller-step
curves receive more sample/computation effort; this is not an equal-budget study.

Within each replicate the same W0,b0 is copied to every method, with matching
initial-state hashes. Data and observation noise have independent PCG64 streams.
Identical-rate comparisons share covariates when their batch sizes agree. Rates
with the same seed pair random draws by iteration, not by GF time; different
batch sizes regroup the same underlying stream. Replicates are independent.

All standard comparison runs save input/resolved configs, conditions, metadata,
raw risk/bias trajectories, diagnostics, summaries, endpoints, paired errors and
linear/log-log PNG/PDF figures. Gradient and stress-study CSVs retain every case,
including failed stress replicates. See [the evidence directory](../results/sgd_validation/),
[protocol](../results/sgd_validation/protocol.json) and
[environment](../results/sgd_validation/environment.json).

## Correctness and gradient expectations

Central finite differences agree with the analytic sample gradient. Independent
three-point Gaussian quadrature integrates the degree-at-most-four loss/gradient
polynomials exactly, testing both full and deficient teacher rank with and
without noise. The expectations agree with the original dense implementation at
rtol=2e-14 and atol=2e-15. The scaled expected gradient agrees with the optimized
GF field. The tests also verify mini-batch averaging and simultaneous updates.

In the twelve d=16–64 Monte Carlo cases, the largest component discrepancy was
**3.782 estimated standard errors**; all were below the predeclared broad
six-standard-error screen. Relative Frobenius errors of the empirical mean weight
gradient ranged from 1.82% to 6.52%, increasing with dimension. These are finite
sampling errors, not numerical accuracy tolerances. The MC check is a consistency
check, not a proof of unbiasedness or a formal simultaneous hypothesis test; the
identity and quadrature checks provide the stronger algebraic verification.
The complete values are in [gradient_unbiasedness.csv](../results/sgd_validation/gradient_unbiasedness.csv).

Replay produces identical raw trajectories in the recorded environment. Tests
also confirm that condition ordering and observation frequency do not change
the updates, noise scale does not change covariates, changing the batch seed
does change the trajectory, and the dense versus automatic risk evaluators leave
the stochastic path unchanged. An exactly realizable rank-8 teacher at d=16
remains below 1e-25 excess risk over the noiseless test, exercising the existing
cancellation fallback rather than a subtractive low-rank risk formula.

## Learning-rate convergence toward GF

The learning-rate study uses a tight DOP853 reference (rtol=1e-11, atol=1e-13).
An independent tight RK45 solve at the same saved times differs by at most
**2.43e-11 in risk and 3.30e-10 in bias mismatch** across all 16 initializations.
Default RK45 differs by at most 8.01e-9 and 2.75e-8, respectively. These differences
are much smaller than the observed stochastic errors. This is cross-method
agreement evidence, not a certified bound on the exact ODE solution.

For each replicate we compute root-mean-squared SGD-minus-GF error across the
saved grid, then average those per-replicate RMSEs. The table gives that mean
and one Monte Carlo standard error across 16 replicates.

| h | Risk trajectory RMSE ± MCSE | Bias trajectory RMSE ± MCSE |
|---:|---:|---:|
|0.004|0.006775 ± 0.000809|0.021262 ± 0.000999|
|0.002|0.004594 ± 0.000451|0.014743 ± 0.000720|
|0.001|0.003522 ± 0.000395|0.010360 ± 0.000571|
|0.0005|0.002193 ± 0.000265|0.007591 ± 0.000484|
|0.00025|0.001357 ± 0.000129|0.005426 ± 0.000346|

Both empirical discrepancies decrease over this tested range. Deterministic
population Euler risk RMSE falls from about 0.001094 to 0.000068, approximately
halving when h halves. Sampling error remains appreciable after deterministic
discretization error becomes small. The Euler baseline uses three initializations,
so its displayed mean is not a matched 16-replicate variance decomposition.
No scaling exponent is fitted, and monotonic convergence is not asserted for
each stochastic path or endpoint.

![Learning rate comparison](../results/sgd_validation/learning_rate_convergence.png)

## Batch size and observation noise

At d=32, h=0.001 and T=2, increasing the mini-batch reduces the mean trajectory
errors. Observation noise increases measured bias error here, while its effect
on the risk error is small relative to the Monte Carlo uncertainty.

| Batch | Noise std | Mean risk RMSE | Mean bias RMSE |
|---:|---:|---:|---:|
|16|0|0.007197|0.028815|
|64|0|0.004114|0.014746|
|256|0|0.002043|0.007234|
|16|0.5|0.007304|0.031580|
|64|0.5|0.004217|0.015972|
|256|0.5|0.001975|0.008118|

The slightly lower risk discrepancy for noisy batch 256 is not evidence that
noise improves learning; eight-replicate error bars overlap. The noisy-loss
offset for sigma=0.5 is exactly 0.125, but this constant does not belong on the
noise-free population excess-risk curves. It does not change the GF drift.

![Batch and noise comparison](../results/sgd_validation/batch_noise_comparison.png)

## Dimension checks and stability limits

All default-rate d=16,32,64 comparison runs were finite and above their exact
rank floors at the saved times. Timings below cover four SGD trajectories; each
has 2,000 updates and 256,000 sampled observations. They are single local timing
measurements, not a repeated performance benchmark or a large-d extrapolation.

| d | r | rs | Total SGD time | Total GF time | Mean risk RMSE vs default GF |
|---:|---:|---:|---:|---:|---:|
|16|8|4|0.222 s|0.025 s|0.002920|
|32|16|8|0.305 s|0.036 s|0.003069|
|64|32|16|0.459 s|0.039 s|0.002124|

The stress study detected **20 nonfinite failures among 60 deliberately
aggressive runs**. These are recorded experimental outcomes, not failed unit
tests. At batch size 1, h=0.05 failed in all four replicates despite being below
the fixed-W mean bias limit 2*delta=0.1. Therefore that scalar bound alone is not
a safe rate-selection rule for the coupled stochastic model.

More seriously, h=0.2 and batch=128 had three detected failures and one finite
trajectory with saved risk about **5.85e71**. At h=0.1, finite batch=32 and 128
runs reached about 2.71e5 and 28.2, respectively. Nonfinite detection is a useful
failure signal, not a stability certificate. No finite outliers were clipped,
silently removed, or pooled into the successful small-rate comparisons.

![Stability stress results](../results/sgd_validation/stability_failures.png)

## Demo and exact verification scope

From a checkout of the experimental branch with the existing dependencies:

```bash
make demo-sgd
make validate-sgd SGD_VALIDATION_DIR=results/sgd-validation-recheck
make test
```

Use a fresh validation directory. `make demo-sgd` uses d=16,r=12,rs=4,T=2,
three initializations, batch=128 and three rates. On this macOS arm64/Python 3.13
environment its simulation took about 0.60 s and its saved experiment, including
figures, about 0.90 s (excluding Python startup). The complete research validation
took about 13.23 s. Timing elsewhere will differ. The preexisting pinned
`requirements-demo.txt` remains available; no package upgrade was required.

![Small matched-initialization demo](../results/sgd_validation/demo/figures/learning_curves_linear.png)

The demo's common floor is about 0.208657; its endpoint mean risks are GF 0.396699
and SGD 0.395749, 0.396241, 0.395860 for decreasing h. The curves overlap closely,
but endpoint error is not monotonic across these three random trajectories.
None of these T=2 means has reached the representational floor.

Checks actually completed:

- Starting PR #5 suite: **228 passed in 33.27 s**.
- New numerical/integration suite: **35 passed in 1.46 s**.
- Complete existing plus new suite: **263 passed in 34.57 s**, including the
  unchanged Streamlit and GF regression tests. No tests or tolerances were removed
  or weakened. After a plot-line style adjustment, all 13 runner integration
  tests passed again in 1.71 s; later tick-label changes only regenerated figures.
- `make demo-sgd`, JSON preview and `make validate-sgd` completed. The final
  validation runs save clean numerical source commit `fc1944c`. All six standard
  bundles exactly replayed the pilot's raw trajectory files after plot-only edits.
- Risk agreement with the original dense implementation, exact initialization
  pairing with the original GF runner, seed/frequency reproducibility, full and
  deficient teacher ranks, near-zero risk, invalid configurations, failed-run
  metadata, output replay and overwrite refusal are covered by tests.
- Generated plots were visually inspected. Source diffs confirm that existing GF
  backend and UI files are unchanged relative to PR #5.

## Limitations and next research steps

This is fresh-data SGD on an infinite Gaussian population, not training on a
fixed finite dataset. It supports a constant rate, Gaussian observation noise
and the existing commuting model only. No SGD UI, schedules, momentum,
checkpoint/resume or HPC backend is included. Failed comparisons keep their
configuration and failure metadata; partial weight trajectories are not saved.

The stochastic tests cover modest dimensions, short times, one spectral setting
and a limited collection of seeds. The gradient checks include full-rank teachers;
the d=16–64 trajectory studies primarily use r<d. There is no conclusion about
d>64, long-time behavior, reaching the global risk floor, or reproducing the
paper's large-scale results. Default h=0.001 is a small research starting point,
not a proven universally stable choice.

Further work should vary delta and initialization scale, extend finite-time
convergence checks to several spectra and ranks, and estimate pathwise uncertainty
with more independent seeds. Comparisons at equal sample budgets would answer a
different efficiency question than the fixed-GF-time studies here. Retain the
validated GF baseline for such work, and inspect both risk and bias rather than
treating finite output or visually overlapping risk curves as sufficient evidence.
