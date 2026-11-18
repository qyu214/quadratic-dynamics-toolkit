# Optimizer Explorer validation

The experiment and UI were developed in a separate Git worktree on `feature/optimizer-explorer` from PR #6 commit `a80a474`. The [design](OPTIMIZER_DESIGN.md) was committed before the optimizer implementation. The [pilot report](OPTIMIZER_PILOT.md) includes the complete rate grid, uncertainty estimates, costs and numerical results. The pilot completed before integration of the UI.

## Clean installation and regressions

The base passed 283 tests before development. Final validation used a fresh macOS arm64 Python 3.13.15 virtual environment installed directly from the repository's pinned `requirements-demo.txt` and the new optional `requirements-muon.txt`. The package consistency check passed. The test run included Streamlit 1.67.0 and CPU PyTorch 2.10.0. With one BLAS/OpenMP thread, **355 tests passed in 53.87 seconds**. All inherited test files and the original GF/SGD implementations are identical to PR #6. [Test result](../results/optimizer_validation/tests.txt)

Independent oracles check two-step momentum/Nesterov recurrences, decoupled decay, auxiliary bias correction, thin-SVD projectors, reconstruction, the zero matrix, and rank-deficient and rectangular matrices. Known singular values passed through a scalar quintic recurrence check the portable matrix polynomial. Rank-one polar tests cover subnormal inputs and entries as large as 1e308, where a direct SVD can report unrepresentable singular values. The implementation rescales these extreme inputs before applying its relative rank test. The scalar statistics tests exercise very small finite variances and large intervals whose limits exceed float64 range.

Practical BF16 mode calls the pinned PyTorch CPU kernel. Tests compare complete sequential updates and buffer state against the public torch.optim.Muon optimizer on tall and wide float64 parameters, with zero, rank-one and random gradients and both Nesterov settings. An additional comparison of 120 updates across shapes, scaling modes and iteration counts found maximum observed absolute differences of zero in both matrix parameters and momentum buffers. The independent scalar-spectrum check applies to the high-precision polynomial, while the public-optimizer check also exercises rounding and parameter-update semantics.

Replay tests verify identical numerical trajectories with fresh timings. The original SGD runner and Explorer reproduce the same risk and bias mismatch at matched rates, inputs and seeds. A failure integration test induces a bounded finite outcome, a finite threshold crossing, and a nonfinite failure in the same experiment. It checks the last finite prefix and missing endpoint contrasts. Simulator and UI tests check that failure counts use the full set of replicates. The pilot recorded 412 bounded finite trajectories. Long-horizon failure probabilities are outside the measured range.

## End-to-end demo

Run `make demo-optimizers` on the experimental branch. A clean-environment run of the [demo config](../configs/optimizer_demo.json) completed at d=16, r=8, rs=4, alpha=beta=.35. Each of the four methods used four matched initializations, batch 32 and 2,048 fresh samples per replicate, giving 64 updates. The demo uses illustrative rates. The independently tuned research comparisons are in the pilot report.

| Method | Mean endpoint risk minus floor | Mean trained bias |
|---|---:|---:|
| SGD | 0.585421 | 0.373670 |
| Momentum SGD | 0.468862 | 0.401766 |
| Exact polar | 0.323962 | 0.518079 |
| Polynomial Muon, float64 | 0.320803 | 0.509946 |

All 16 outcomes were bounded finite through the demo horizon. The common floor was 0.14994703024850659. The CLI wrote input and resolved configs, raw trajectories, replicate outcomes, summaries, paired differences and environment metadata. A separate clean-environment replay of the existing d=64, beta=.6 pilot and the d=32 BF16 subset reproduced every parsed sample, step, risk, gap and bias mismatch across 544 and 136 saved rows, respectively. Wall time is measured again on replay.

## Integrated Streamlit checks

Four Streamlit AppTest cases exercised the application entry point with real optimizer data. They covered a user-editable four-method comparison with independent batch sizes, the fixed-sample protocol, the single-method path, learning-rate and polynomial-iteration sweeps, scalar bias and bias mismatch displays, runtime, uncertainty and both horizontal axes. Tests checked invalid budgets, nonfinite runs, download bytes, archive contents, literal condition labels and opening older pilot bundles that record bias mismatch only. A counted runner made one simulation call for the comparison, including subsequent plot changes, parameter edits, downloads and opening the saved result in a fresh session.

A live Streamlit service launched via `make ui` in the clean environment returned its healthy status. Through the service's WebSocket connection, the smoke check selected the Explorer, compared all four methods, ran 16 trajectories, switched to the gap plot and downloaded the actual PNG from the service. Exactly one new run directory was created across the run and replot. The downloaded plot and pilot figures were visually inspected. The installed Chrome process exited during macOS application registration before connecting. The interactive checks therefore cover Streamlit widgets, session protocol and rendered scientific plots. Browser layout and browser-specific behavior were not visually verified.

![Population risk minus floor from the live Streamlit demo](../results/optimizer_validation/live_gap.png)

## Using the evidence

The pilot has eight held-out replicates per condition and 64 updates at batch 32. Both Muon variants selected the same interior rate. SGD and momentum selected their respective upper grid endpoints, leaving rate optimality unresolved. Uncertainty intervals are pointwise across paired seeds. Comparing methods at a fixed sample budget can change both batch size and number of updates. Runtime includes exact risk evaluation at every update, which is necessary for the recorded growth classifications. The reference precision timings include the CPU conversion and kernel call. They describe the specified machine and environment.

New bundles include trained bias and sample SDs as well as the original pilot metrics. The per-condition pilot directories record numerical source commit `1a3cac7`; their saved curves can be explored directly. The addition of trained bias and the extreme-magnitude safeguards occurred after the pilot. Reference support is pinned to one PyTorch build family because it accesses a private kernel. Portable float64 comparisons work with the standard UI dependencies.
