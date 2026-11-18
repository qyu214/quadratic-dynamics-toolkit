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
