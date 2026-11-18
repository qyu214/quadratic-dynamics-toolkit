# Numerical performance investigation

Base: Phase 1 commit `0a91e181f5ec12a85d2932534671461933f866ab`.
The archived solver in `scripts/_phase1_reference.py` differs only in its import
path and header. The original dense risk/gradient remains in `src/methods.py`.
The original 87 tests passed before changes (11.33 seconds).

## Baseline protocol

Each measurement uses a fresh Python process, one BLAS thread, the same
`SeedSequence([20261019,d,rs,0])`, alpha=beta=0.35, full-rank teacher,
T=2, 21 log-spaced outputs including zero, rtol=1e-8, atol=1e-10, RK45.
Three repetitions measure timing variability, not three random initializations.
Timings exclude imports and include risk evaluation; setup is recorded separately.
Peak RSS includes imports, input matrices and integration/risk temporaries;
it is the operating system process high-water mark, not Python-only allocations.
RHS and risk timers are nested in total time. Integration time includes RHS.
The accepted-step count comes from the public RK45.step method; saved time points
are not internal steps. Rejected steps are not exposed by SciPy.

```bash
python -m scripts.benchmark_numerics --dimensions 256 512 --output results/performance/numerics/baseline.jsonl
python -m scripts.benchmark_numerics --dimensions 1024 2048 --output results/performance/numerics/baseline_large.jsonl
```

| d | rs | total s | RHS s | risk s | peak MiB | saved states MiB | accepted steps | nfev |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|256|32|0.02372|0.01181|0.00320|78.0|1.31|71|428|
|512|32|0.03841|0.01615|0.01007|88.0|2.63|62|374|
|1024|32|0.09522|0.03238|0.04193|129.4|5.25|70|428|
|2048|32|0.28082|0.05130|0.19200|266.0|10.50|62|374|
|256|64|0.03788|0.02022|0.00385|82.0|2.63|72|440|
|512|128|0.11598|0.06493|0.01815|109.2|10.50|59|362|
|1024|256|0.70605|0.37421|0.13519|238.4|42.00|62|374|
|2048|512|3.80085|2.13627|0.76092|725.0|168.00|49|302|

Values are medians of the three raw measurements in
`results/performance/numerics/baseline*.jsonl`. These are short-horizon scaling
experiments, not forecasts for long-time convergence.

The existing low-rank RHS is already O(d rs^2) and stays unchanged. Dense
saved-time risk evaluation constructs multiple d-by-d arrays and also computes
an unused gradient. It dominates the fixed-width large-d case. Integration
remains dominant at proportional width. The covariance is already a vector;
only the teacher is stored densely. solve_ivp retains all requested W states
and transiently concatenates output blocks, so the final array size alone
underestimates the peak. Parallel execution already exists and multiplies
per-worker memory. Plotting and orchestration will be measured separately.


## Risk identity and cancellation handling

Write D=diag(lam), G=WW^T/rs, s_i=lam_i B_ii, and
U=D^(1/2)W/sqrt(rs). Then

    ||D^(1/2)(G-B)D^(1/2)||_F^2
      = tr((U^T U)^2) - 2 sum_i s_i (UU^T)_ii + sum_i s_i^2.

The cyclic trace identity removes the d-by-d Gram matrix. Computing
K=W^T D W/rs and q_i=lam_i ||W_i||^2/rs gives

    covariance risk = sum(K*K) - 2 dot(s,q) + dot(s,s)
    e = b - sum(q),     risk = covariance risk + e^2/2.

Cost is O(d rs^2) with O(d rs + rs^2) workspace. For rs proportional
to d this remains cubic arithmetic; it is not a linear-time algorithm.
The normalized teacher and covariance can both be stored as d-vectors.
`make_diagonal_model` retains its dense return type for legacy callers.

Direct subtraction of three O(1) terms loses relative accuracy at tiny risk.
`risk_evaluator="auto"` screens the covariance term against
`8 eps (d+rs) (|a|+|c|+|h|) / 1e-8`. This is a conservative floating-point
screen, **not** a certified bound or a modification of ODE tolerances. When
unsafe, it computes row blocks of G-B and sums their weighted squares. It
never clips negative trace results to zero. With rs>=d it uses blocks directly;
a larger rs-by-rs Gram offers no arithmetic advantage. `blocked` forces this
stable path, and `dense` calls the original risk-and-gradient implementation.

Blocks use at most 128 rows and target a 4 MiB dominant scratch array (at least
one row). Their cost is O(d^2 rs), but they avoid an unused gradient and full
residual/weighted/teacher matrices. At tiny risk, summation order can change the
bias trace by rounding units. Tests isolate covariance error and bound this
bias contribution explicitly; bitwise equality at risks near eps^2 is not a
meaningful guarantee across BLAS layouts. The dense implementation is unchanged.

Risk microbenchmarks use 10 evaluations after warm-up per fresh process, three
process repetitions, both width regimes, and both random states and an almost
interpolating rank-rs teacher (relative weight perturbation 1e-8). Raw results:
`results/performance/numerics/risk.jsonl`. Ordinary-state auto evaluation at
(d,rs)=(2048,32) takes about 0.073 ms versus dense 17.50 ms; at (2048,512),
3.35 ms versus 31.3 ms. These are evaluator timings, not end-to-end speedups.
Near interpolation, the extra trace attempt makes auto slower than forced
blocks, but both are faster and smaller than dense evaluation in these tests.
Covariance-risk tests also cover full-rank interpolation down to about 1e-24,
exact representable residuals, rank-deficient teachers, and attainable floors.


## Integration methods and reference validation

`method` selects RK45 (unchanged default), DOP853, or LSODA. Phase 1 retains
rtol=1e-8/atol=1e-10; the legacy solver entry point retains 1e-6/1e-8.
`max_step` and `first_step` retain their meanings. The RHS arithmetic is unchanged.
`solver_diagnostics.csv` records nfev, njev, nlu, accepted steps, saved points,
state dimension, timings, retained state bytes and risk evaluation paths for
every condition/replicate. The Python solver keeps its three-array return;
`return_diagnostics=True` adds a fourth dictionary. Timers instrument the same
work in the archived baseline and current solver.

Each numerical benchmark uses dense risk evaluation on a DOP853 reference at
rtol=2e-13/atol=2e-15, cross-checked with RK45 at 1e-12/1e-14 and DOP853 at
1e-12/1e-14. Reference differences, all saved observable arrays, and solver work
are retained in `results/performance/numerics/references/`. Reference validation
fails if any observed risk or bias discrepancy exceeds 1e-8. This is an empirical
convergence check, not proof of exact solutions. Risk and bias errors are
reported separately over the whole requested grid, and at the endpoint.

At d=2048, rs=512 (21 outputs, T=2), median original RK45 time is 3.70 s;
guarded risk plus compact teacher reduces it to 3.21 s. DOP853 takes 3.51 s
and peaks at about 791 MiB versus RK45's 607 MiB. Its maximum bias error is
9.69e-5 versus RK45's 3.65e-7 at the same tolerances. At fixed rs=32,
d=2048, total time falls from 0.262 s to 0.086 s using RK45, or 0.075 s using
DOP853, but DOP853 again has larger observable errors. Equal local tolerances
do not imply equal global accuracy. High-dimensional error norms can dilute
a single bias component among many weights. DOP853 is an option to benchmark,
not a new default. No tolerances were relaxed to obtain the adopted speedup.

The controls study (d=256, rs=32, T=10) compares rtol=1e-6,1e-8,1e-10 with
atol=rtol/100, max_step=0.05,0.2,unbounded, and 21,101,501 output points.
The looser trials measure trade-offs only. RK45 has identical nfev and accepted
steps across output grids; DOP853 has identical accepted steps but can spend
additional RHS evaluations constructing its dense interpolants. Neither saved
time count nor nfev is an internal-step count.

For fast bias dynamics, put F=W' with the 2e Sigma W term removed. Then

    e' = -(1/delta + 4 ||Sigma W||_F^2/rs)e
         - (2/rs) tr(W^T Sigma F).

Freezing the slow weights exposes a fast decay rate at least 1/delta. The
small-system study (d=16,rs=4) reduces delta from .05 to .005 to .0005.
RK45 nfev increases 542 -> 1922 -> 8852. LSODA uses 0 -> 7 -> 25 Jacobian/LU
operations and becomes useful in the stiff cases. At delta=.0005 it takes
about 0.017 s versus RK45 0.075 s, with a different accuracy trade-off.
These results do not justify LSODA for large systems: its unstructured dense
Jacobian needs O((d rs)^2) memory and expensive factorization. Configuration
rejects LSODA above 2048 state variables as a conservative resource guard.
BDF/Radau were not adopted; no sparse Jacobian or large-system implicit solver
was developed. See SciPy's [solve_ivp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html),
[RK45](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK45.html),
[DOP853](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html), and
[LSODA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.LSODA.html)
API documentation for integration and interpolation semantics.

Regression status at this stage: 126 tests passed, including the original 87;
archived RK45 with dense risk is bitwise identical on tested trajectories.
An LSODA diagnostic serialization issue (NumPy integer counters) was fixed by
normalizing counters to Python integers; it did not affect numerical results.
