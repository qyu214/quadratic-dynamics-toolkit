# Calibrated learning rates for finite-budget quadratic SGD

The selected online rate ranged from .00476 to .016 across the three isotropic dimensions. Coloring the d=32 covariance moved the selected rate from .00566 to .01131. The d=32 colored mini-batch experiment selected .032. A linear-in-batch extrapolation from the common isotropic calibration proposed .17857 and all six held-out trajectories failed. Changing the sample budget or initialization altered the selected rate even with identical d and covariance. The few tuning seeds leave considerable uncertainty about the underlying optimum.

## Protocol

The online experiment uses the update in §3.1 of Yu et al., *Feature Learning in High Dimensions under Structured Covariance*. Every fresh Gaussian observation supplies the gradients of the half-squared prediction loss evaluated at the pre-update weights and bias. The matrix rate is η and the scalar rate is η/δ with δ=0.05. Initial W entries are independent N(0,1/d) and b is independent N(0,1). Risk is the toolkit's exact noise-free population excess risk. The pilot instantiates r=8, rs=4 and zero observation noise. Batch size one is the online setting. The mini-batch extension averages those sample gradients before the update. The numerical values here refer to this specific convention. [Manuscript main-text update](https://openreview.net/pdf?id=Up11AQvPhV)

Each tuner invocation minimizes mean terminal risk at a fixed number N of fresh samples. The settings, search boundaries, stopping rules and random seeds are recorded. Three paired tuning replicates evaluate each tested rate. After selection is frozen, six independently seeded held-out replicates evaluate the selected rate and adjacent tested rates. A rate with a missing endpoint has no full-cohort risk score. A finite run exceeding the growth threshold remains in the terminal risk score. The separate empirical instability bracket uses the first tested rate with at least half of the tuning runs classified as exploding finite or failed. With three tuning trials that decision can depend on two paths. Each candidate's raw count and 95% Wilson interval accompany the risk score. [Candidate table](../results/lr_pilot/all_candidates.csv)

We keep r and rs fixed when increasing d to avoid changing capacity or the matrix-rate units. The tested teacher and covariance exponents sum to 0.7. Consequently the normalized covariance-weighted teacher spectrum on its eight nonzero modes and the four-mode theoretical floor agree across these comparisons. The colored condition changes both the covariance weights and the compensating teacher exponent. The isotropic β=0 control extends to the boundary of the paper's positive-exponent regime. Traces below use the actual finite d sum, including the ambient directions outside the teacher support.

The anchor is d=32, β=0, B=1, N=256 with standard initialization. We freeze c=32η_anchor using the anchor tuning split alone. Five scale hypotheses then supply rates without retuning c. Let S=trΣ and Λ=λmax(Σ)=1 on this grid.

| Rule | Predicted matrix rate |
|---|---|
| Inverse dimension | c/d |
| Inverse covariance trace | c/S |
| Square-root batch | c√B/S |
| Linear batch | cB/S |
| Saturating batch | (34/32)cB/[S+(B+1)Λ] |

The saturating rule has the multiplier 34/32 because S=32, Λ=1 and B=1 at calibration. All five rules give the same anchor rate. The Gaussian fourth-moment operator provides motivation for this last denominator. Applying it to terminal risk in the coupled nonlinear network is an empirical hypothesis. Identical proposed rates reuse one held-out realization per replicate. Local tuning and the externally calibrated rules use the same evaluation seed pairs for paired risk differences. The plots display a difference only when every planned endpoint exists on both sides.

The primary reference setting for the batch, budget and initialization changes is d=32, β=0.6, B=1, N=256. The budget comparison doubles N at fixed B. The batch comparison uses B=8 with N held fixed, changing both update noise and the number of updates. The rescaled initialization draws the same underlying standard normals with entry standard deviation 1/√S. Thus the expected initial student quadratic trace, tr(WᵀΣW)/rs, equals one, compared with S/d under the standard initialization. This matched rescaling is a pilot choice. The independent normal bias draw and the link between scalar and matrix rates remain the same.

## Finite-budget results

Every tuning run found an interior discrete minimum and observed the instability criterion within its scan. The two brackets are separate measurements. The risk bracket lists the tested neighbors immediately below and above the selected rate. The instability bracket lists tested rates either side of the first observed unstable fraction of at least 1/2. Neither interval has a coverage interpretation as a confidence interval for a population parameter.

| Case | d, β, B, N | Selected η | Adjacent risk probes | Observed instability bracket | Held-out mean population risk [95% t interval] |
|---|---|---:|---|---|---|
| Anchor | 32, 0, 1, 256 | .00566 | [.00400, .00800] | [.01600, .02263] | .917 [.793, 1.042] |
| Isotropic 16 | 16, 0, 1, 256 | .01600 | [.01131, .01745] | [.02263, .03200] | .513 [.466, .561] |
| Isotropic 64 | 64, 0, 1, 256 | .00476 | [.00400, .00566] | [.00800, .01600] | 1.087 [1.017, 1.157] |
| Colored 32 | 32, .6, 1, 256 | .01131 | [.00800, .01600] | [.04525, .06400] | .741 [.501, .981] |
| Colored 64 | 64, .6, 1, 256 | .01600 | [.01131, .01745] | [.02263, .03200] | .879 [.467, 1.292] |
| Longer | 32, .6, 1, 512 | .03490 | [.03200, .03805] | [.04525, .06400] | .821 [.222, 1.420] |
| Batch eight | 32, .6, 8, 256 | .03200 | [.02691, .03805] | [.06400, .12800] | .854 [.687, 1.021] |
| Rescaled | 32, .6, 1, 256 | .00566 | [.00400, .00800] | [.04525, .06400] | .809 [.658, .959] |

All eight frozen rates had **0/6 unstable held-out runs per condition**, using peak risk at every update. The pointwise two-sided Wilson 95% interval for zero of six extends from zero to .390. At each tuning candidate the denominator was three. A 2/3 event fraction has an approximate 95% interval [.208, .939]. The fixed-W scalar mean-bias recursion has multiplier 1−η/δ and stability limit 2δ=.1. The mini-batch instability bracket spans that value, so a covariance-only explanation would be incomplete. [Rate and stability brackets](../results/lr_pilot/tuner_results.csv)

![Tuning risk at tested matrix rates and positions of incomplete trials](../results/lr_pilot/risk_profiles.png)

The largest budget change illustrates selection noise. On the longer run, the lower neighbor η=.032 beat the frozen .03490 on held-out seeds by .1215 mean risk (paired interval [.0614, .1815] for selected minus lower). The estimate for .03490 had a wide interval and the tuner had only three training replicates. The result warrants a larger independent confirmation at these neighboring rates. In the rescaled case, both the initialization norm and initial student trace changed while the observed instability bracket remained [.04525, .064]. These short trials cannot establish a universal law relating N or the initialization scale to η.

## Comparison of candidate scales

The anchor gives c=.1810193. At β=0, S=d so inverse dimension and inverse trace coincide. The isotropic online selected products dη were approximately .256, .181 and .304 at d=16, 32 and 64. At d=32, β=.6, S=8.110, inverse dimension predicted .00566 and inverse trace .02232, bracketing the tuned .01131. Their mean held-out risks were .792 and 1.163 against .741 for tuning. The paired risk differences from tuning were .050 [−.176, .276] and .422 [−.631, 1.475]. At d=64, β=.6, S=11.284, the inverse trace prediction .01604 closely matched the selected .016. In that case its paired risk difference was −.00007 [−.00330, .00317]. These data distinguish the proposed rates on colored inputs, with insufficient precision to rank the two formulas across models.

| Batch-eight rule | Predicted η | Finite endpoints | Held-out mean risk | Paired difference from tuned [95% interval] |
|---|---:|---:|---:|---|
| Inverse dimension | .00566 | 6/6 | .914 | .060 [−.052, .171] |
| Inverse trace | .02232 | 6/6 | .874 | .021 [−.030, .071] |
| Square-root batch | .06314 | 6/6 | .887 | .034 [−.173, .240] |
| Linear batch | .17857 | 0/6 | unavailable | unavailable |
| Saturating batch | .08993 | 6/6 | 2.148 | 1.294 [−.026, 2.614] |
| Tuned | .03200 | 6/6 | .854 | 0 by construction |

In this cell N=256 permits 32 updates at B=8, compared with 256 updates at B=1. Increased batch size reduces gradient variance per update and changes the number of updates. For the calibrated linear batch rate η/δ=3.57 exceeds the scalar bias stability limit of two. All six paths became nonfinite. The saturating rate remained below that limit but produced comparatively high terminal risks. All five rules share the initial calibration, which also has sampling uncertainty. The reported paired intervals condition on the chosen calibration and frozen tuning results. [Calibrated rates and all outcomes](../results/lr_pilot/scale_results.csv)

![Paired held-out risk of calibrated rate rules relative to each tuned setting](../results/lr_pilot/calibrated_scales.png)

## Runtime and numerical checks

The driver first timed 32 updates at d=16, 32 and 64 with batches one and eight, taking three independent probes per pair. Local median cost ranged from 23.6 to 26.8 μs/update with one BLAS thread. These measurements gave about 4.04 seconds of projected trajectory work at the configured upper bound of 150,816 updates. The driver allowed up to 606 trajectory executions for this design and checked its 180-second elapsed cap before each new case.

The completed 555 executions comprised 18 timing, 225 tuning, 144 held-out tuner and 168 held-out scale evaluations. The trajectory timers totaled 3.39 seconds. Full simulation, CSV processing, summaries and figure rendering took 10.69 seconds before archiving. Across that constructed grid 520 executions were bounded finite, nine had finite peak excursions and 26 became nonfinite. Configurations reuse common seeds and rates, so these pooled counts describe computational outcomes rather than independent estimates of general failure probability. [Pilot metadata](../results/lr_pilot/pilot.json) · [Timing measurements](../results/lr_pilot/runtime_probe.csv)

All 113 raw numerical bundles and eight tuner bundles recorded complete status and clean source revision `1205b0c`. Repeated executions of the selected rate for the calibrated comparisons reproduced the initialization and endpoint risk, gap and bias mismatch exactly for all 48 held-out paths. We verified the initialization/data seed pairing and common floor .1499470302485066 in every raw bundle. The 26 nonfinite outcomes retain their first detected failure step and finite prefix. The saved intervals use the code at measurement time, including floating-point roundoff of approximately 3×10⁻¹⁷ in zero-event Wilson lower limits. Current code returns exact zero at that boundary.

The fixed-budget objective combines elapsed optimization time, discretization and sampling noise. At fixed sample count, a smaller η also traverses less matched GF time. The separate tracking experiment holds GF time fixed and measures trajectory errors. The paired tracking measurements and mathematical note report the resulting trajectory errors and proof strategies. [Fixed-time tracking results](LR_TRACKING.md) · [Mathematical conventions and research directions](LR_THEORY.md)

## Software validation

The starting Explorer revision `4c4db98` passed all 355 existing tests. On the experimental branch, `make test` passed 401 tests in 49.23 seconds, including all existing GF, SGD, Muon reference and UI tests. The additional tests exercise both directions of rate expansion, local refinement, censored and nonmonotone instability evidence, finite excursions, nonfinite cohorts, seed separation, saved replay, Gaussian moment identities and the two-coordinate GF clock. The new research code calls the existing Explorer and GF entry points.

A fresh replay of the colored d=32 online search reproduced all 13 candidate/split bundles. The selected rate, complete search history and all numerical trajectories were identical. Differences in recorded probability intervals were at most $2\times10^{-16}$ after the endpoint rounding correction. An independent replay of the tracking driver reproduced all 30 paths' risk and bias measurements, all tracking summaries and all GF cross-checks exactly on this host. Runtime fields were excluded from numerical replay comparisons. The `make tune-lr` example also completed at its own 128-sample budget, selecting $\eta=0.02263$ with held-out mean risk 0.7941.

## Reproduction

Run from the branch root in the tested project environment. Use a new directory to preserve prior results.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m scripts.lr_pilot --output results/my-lr-pilot --archive
```

The driver writes its plan before taking measurements, then saves its cost probe and the tuner and held-out outputs. The portable bundle archive includes every per-rate resolved configuration, initialization hash, seed sequence, trajectory, run status, paired summary and tuner search history. Extract it to reopen a constituent Explorer experiment or replay its resolved config. Per-run metadata identifies the numerical source revision and dependency versions. Wall times vary by host. [Pilot source](../scripts/lr_pilot.py) · [Experiment evidence](../results/lr_pilot/)
