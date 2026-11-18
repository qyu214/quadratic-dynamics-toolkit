# Numerical performance investigation

Base: Phase 1 commit `0a91e181f5ec12a85d2932534671461933f866ab`.
The archived solver in `scripts/_phase1_reference.py` differs only in its import
path and header. The original dense risk/gradient remains in `src/methods.py`.
The original 87 tests passed before changes (11.33 seconds).

Measured improvements preserve the existing GF RHS and tolerance defaults.
[Full tables](BENCHMARK_TABLES.md) include every tested configuration and timing
ranges; [raw measurements](../results/performance/numerics/) include all repeats.
Tests, raw results, and plots are committed with the implementation.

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


## Memory: measured motivation and optional streaming

The original storage pilot at d=512, rs=128, 501 outputs reached 642 MiB RSS,
with a 250.5 MiB final weight-state array. The 21-output case used about 109 MiB.
Both needed 59 accepted RK45 steps and 362 RHS calls. This justified an optional,
small public-API sampling loop instead of checkpoint restarts or a new solver.

`state_storage="stream"` keeps one uninterrupted SciPy RK45/DOP853/LSODA instance,
uses its public `step()` and `dense_output()`, samples exactly the requested times,
and immediately reduces each sample to risk and bias. Sampling batches target
4 MiB (at least one state, at most 32 samples); only the output sampling is
batched, **not integration**. No step history is reset. The original `solve_ivp`
path is still the default `state_storage="retained"`. Both modes retain the
O(number of saved times) risk/bias arrays. No weight checkpoint API was added.

In repeated measurements, d=512,rs=128,501 outputs used 642.2 MiB and 0.651 s
originally, 637.7 MiB and 0.309 s with guarded risk but retained states, and
93.8 MiB and 0.211 s with streaming. At d=2048,rs=512,21 outputs, streaming RK45
used 278.5 MiB and 2.91 s, versus original 732.8 MiB and 3.70 s. Small 21-output
runs show little or no streaming speed gain; e.g. d=256,rs=64 is essentially
equal within measurement variation. Streaming is primarily a memory option.
DOP853 retains more stage/interpolation workspace even when streaming.

The covariance was already a vector. A new compact teacher API preserves its
normalization exactly and removes the dense teacher from the Phase 1 runner.
A separate dense-teacher/guarded-risk benchmark isolates this choice: at
d=2048 it saves about 32 MiB in both width regimes. At smaller dimensions the
memory benefit is modest and timing is noisy; no separate teacher speedup is
claimed. The original dense model API remains available to legacy code.

The 4 MiB block/sample targets bound one principal array, not the whole process.
SciPy stages, interpolation coefficients, current/previous weights, RHS scratch,
BLAS temporaries, imports and allocator retention still contribute to peak RSS.
`retained_state_bytes=0` in streaming means no accumulated output weight array;
it does **not** mean zero solver-state memory. Rejected step counts are unavailable.

![Runtime and memory by dimension](../results/performance/numerics/figures/scaling.png)

![Output-grid storage cost](../results/performance/numerics/figures/output_storage.png)

## Orchestration, processing and existing parallelism

The existing spawn pool and deterministic job order are preserved. A separate
pipeline study measures four trajectories (101 outputs, T=2) with 1,2,4 workers.
It includes pool startup, job serialization, result collection and shutdown.
At d=32,rs=8, one worker takes 0.079 s while two take 0.790 s and four 0.929 s:
startup dominates. At d=512,rs=128, serial takes 0.624 s; neither pool helps.
At d=1024,rs=256, two workers improve 3.72 s to 3.52 s, while four take 3.90 s.
Do not assume more workers help short studies. Longer jobs may amortize startup,
but were not benchmarked here. Existing parallelism was not reimplemented.

Summary/DataFrame processing takes roughly 0.007–0.013 s; CSV writing is also
small. PNG/PDF plotting takes about 0.43–0.54 s for the two figures, dominating
the smallest studies but becoming minor relative to larger simulations.
All figure generation is outside numerical timing and outside accuracy checks.

Worker jobs report their own peak RSS; the table gives parent peak RSS and the
sum/max of worker high-water marks. These are **not simultaneous aggregate RSS**.
They are conservative planning proxies and count shared pages per process.
In the d=1024 four-worker case, reported worker peaks sum to about 2051 MiB,
plus about 203 MiB parent peak. One worker's process peak is about 750 MiB.
Serial parent and worker are the same process and must not be added together.
No persistent pool, new parallel backend, or plotting optimization was adopted:
the measured main numerical bottlenecks offered more useful gains.

## Accuracy and adoption decisions

Across both complete dimension/width regimes, guarded-risk, compact-teacher and
streaming RK45 results differ from the archived implementation by at most
6.67e-16 in risk and 1.34e-15 in bias mismatch. nfev and accepted-step differences
are zero. These changes improve computational efficiency without changing the
integration trajectory. Selecting dense risk with retained RK45 is bitwise equal
to the archived solver on the regression cases.

Across all 15 reference configurations, the worst RK45-versus-tight-DOP853
reference differences are 1.37e-11 risk and 3.41e-11 bias. Tightening DOP853
changes risk by at most 4.61e-11 and bias by 3.11e-10. These empirical reference
uncertainties are well below the default-tolerance errors shown in the tables;
comparisons at extremely small errors should respect this reference resolution.
The risk oracle tests additionally use 70-digit Decimal arithmetic on rotated
full-rank/rank-deficient almost-interpolating states, including perturbations
1e-12 and risks around 1e-24. The raw trace formula fails tiny-risk tests;
the guarded and residual implementations avoid that cancellation.

![Runtime versus numerical accuracy](../results/performance/numerics/figures/runtime_accuracy.png)

| Choice | Adopted? | Where useful / limitation |
|---|---|---|
| Guarded trace risk | Default | Large d with rs<d and risk away from cancellation; observed gains in both required regimes |
| Residual blocks | Automatic fallback or explicit option | Near interpolation; forcing blocks avoids the wasted trace attempt; still O(d^2 rs) |
| Compact teacher | Default in Phase 1 runner | O(d) storage; legacy dense model API preserved; largest benefit at large d |
| Streaming sampled outputs | Optional | Large saved grids and/or weight matrices; modest speed gains, substantial memory savings; keep retained fallback |
| DOP853 | Optional | Often faster at fixed small width, sometimes worse at large proportional width and at matched accuracy; benchmark both |
| LSODA | Small systems only | Helpful for fast-bias stiffness; dense Jacobian prevents a large-state recommendation |
| Looser tolerances | Not adopted | Faster trials can have much larger risk/bias error; defaults unchanged |
| Smaller output grids | User choice | Reduce storage/evaluation cost; do not assume fewer internal steps |
| Integration restarts/checkpoints | Not adopted | Would disturb adaptivity; the simpler sampling loop already gives meaningful memory savings |
| More workers | Existing option retained | Helps only when work amortizes spawn/IPC costs and memory permits; four workers did not help the tested short studies |

## Planning experiments up to d=8192

The measured scaling runs stop at d=2048. **The following are array-size estimates,
not d=8192 benchmarks or runtime forecasts.** Let n=d*rs+1. One state uses 8n bytes;
the final retained output array uses 8nN bytes, with additional temporary blocks
and concatenation during solve_ivp. RK45 stores 7n stage entries; DOP853 stores
16n extended stage entries in the tested SciPy version. These are lower bounds
on workspace, not peak-memory estimates.

| d | rs | one state MiB | dense teacher MiB | 101 saved states MiB | RK45 stages MiB | DOP853 stages MiB |
|---:|---:|---:|---:|---:|---:|---:|
|2048|32|0.50|32|50.5|3.5|8|
|2048|512|8|32|808|56|128|
|8192|32|2|512|202|14|32|
|8192|2048|128|512|12928|896|2048|

For d=8192,rs=32, start with one BLAS thread and one worker, compact spectra,
RK45 at the existing tolerances, and streaming for dense output grids. Begin
with a short run, inspect nfev, fallback counts and process RSS, then validate
risk **and bias** against tighter tolerances. The compact teacher alone avoids
a 512 MiB logical dense array. Measured small-width gains support testing this
regime, but no 8192 runtime is promised.

For d=8192,rs=2048, a single weight state is 128 MiB, and 101 retained outputs
alone require about 12.6 GiB. Solver/RHS workspaces add substantially more.
Streaming removes the retained-output term but cannot remove O(d rs^2)
arithmetic or O(d rs) states/stages. Proportional width remains cubic work in d;
low-rank risk is not a cure for this regime. Start with one worker on a machine
with ample measured memory headroom, a short grid, and verify resources before
extending the horizon. Avoid LSODA/BDF/Radau with an unstructured dense Jacobian:
at this size one Jacobian would require roughly 2 PiB, before factorization.
No large-state implicit benchmark was attempted.

## Reproduction, exact changes, verification and limits

Environment: macOS 26.6.2 arm64, Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1,
Apple Accelerate BLAS. [Environment metadata](../results/performance/numerics/environment.json)
records the installed versions and thread controls. All four BLAS/OpenMP thread
environment variables are set to 1 before worker imports. Measurements use
fresh subprocesses, three repetitions, fixed initial conditions, and sequential
case execution. Process peaks come from getrusage (native arrays included).
There are 426 measured records plus reference validations and the memory pilot.
Some timings show OS variability, especially the dense-teacher d=512,rs=128
case; raw repeats and min–max bands are retained rather than deleting outliers.

```bash
make test
make demo
make experiment CONFIG=configs/numerical_comparison.json WORKERS=1
make benchmark-numerics BENCHMARK_DIR=results/performance/reproduction DIMENSIONS="256 512 1024 2048"
make report-numerics BENCHMARK_DIR=results/performance/reproduction
# Regenerate figures/tables from the committed measurements without rerunning ODEs:
make report-numerics BENCHMARK_DIR=results/performance/numerics
```

Individual groups are available with `python -m scripts.benchmark_numerics --help`.
The benchmark driver refuses existing output files, validates references before
measuring, and has a five-minute timeout per child. Reference caches are local
to the selected fresh output directory; use a new directory after code or
dependency changes. Full-size cases were attempted only after bounded pilots.
Pipeline memory can exceed 2 GiB across workers; run individual groups for a
smaller budget. The report script reads saved data and never reruns simulations.

Changes are confined to:

- `src/risk.py`: trace identity, roundoff guard, residual blocks and dense fallback.
- `src/dgps.py`: vector spectrum helper; existing dense API and normalization preserved.
- `src/methods_optimized.py`: method selection, diagnostics and optional streaming;
  the complete `low_rank_field` source is identical to Phase 1.
- `src/experiment_config.py` and `src/experiments.py`: validated options, compact
  teacher use, per-trajectory diagnostics CSV. Existing return types stay default.
- Two new test files (57 new tests), benchmark/reference/report scripts, a numerical
  comparison JSON, Make targets, documentation and measured artifacts.

The original 87 tests remain unchanged. The final 144-test suite passes, including
seed/parallel reproducibility, legacy workflows, rank floors, normalization,
new options/replay/grouping, solver comparisons, cancellation/Decimal checks,
streaming on sparse/dense/clustered grids, step counts and failure handling.
No tolerances in the original tests or numerical defaults were weakened.


CLI and artifact verification also completed:

| Check | Result |
|---|---|
| `make demo` | Complete: 9 trajectories, 549 raw rows, 9 diagnostic rows, four PNG/PDF files |
| `make demo-project3` | Complete: 21 finite risk outputs; final risk 0.214622 |
| Numerical comparison JSON via `make experiment ... WORKERS=1` | Complete: four conditions, 164 raw rows, four diagnostic rows and four figures |
| `make report-numerics` on committed results | Rebuilt all tables and six PNG/PDF benchmark figures without ODE runs; PNGs visually inspected |
| Benchmark artifact audit | 426 records; all eight dimension/width pairs; all RK45 work-count comparisons equal; both CLI bundles complete |
| Benchmark Make commands | Expanded with `make -n`; every underlying group was executed during the staged study, rather than rerunning the entire suite as one Make invocation |
| Source preservation | Low-rank RHS source identical; original dense risk file and all original test files unchanged |


Limits: these are short-horizon, single-seed timing studies (replicates measure
runtime variability). They do not establish performance over all spectra,
initializations or long-time convergence. Local ODE tolerances are not global
observable-error guarantees. The guard is a conservative heuristic; use the
blocked/dense options and convergence checks for delicate near-floor studies.
The current maximum-time and full raw-result collection behavior remains;
no resume, disk-backed risk stream, GPU backend, GUI, noncommuting model, online
SGD or automatic scaling-law verification was added. The existing UI branch
and original Project 3 repository were not modified.
