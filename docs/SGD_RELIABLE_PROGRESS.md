# How large a learning rate still permits reliable online SGD progress?

Over 256 fresh examples the largest tested matrix rates with independent positive evidence for the progress rule below were **0.016 at $d=16$ under isotropy** and **0.02263 at $d=32$, $\beta=0.6$**. Higher probes gave both inconclusive evidence and clear deterioration. The screen's lowest-mean-risk rates were 0.01131 and 0.016 respectively. These are finite-grid measurements with a specified horizon and initialization distribution.

| Condition | First one-step descent boundary at initialization, median [range] | Earlier fixed-budget selection | New screen risk minimum | Largest rate supported on independent evaluation | Higher independent probes |
|---|---:|---:|---:|---:|---|
| $d=16$, $\beta=0$ | .01035 [.00125, .06331] | .01600 | .01131 | .01600 (30/32) | .02263 inconclusive, .03200 below target |
| $d=32$, $\beta=.6$ | .02790 [.00390, .06403] | .01131 | .01600 | .02263 (29/32) | .03200 inconclusive, .04525 below target |

The first column of measurements summarizes eight fixed initial states with their next example integrated analytically. The risk and reliability columns concern full stochastic paths. The comparison uses the Section 3.1 matrix rate $\eta$, scalar rate $\eta/0.05$, half-squared loss, and standard independent $N(0,1/d)$ weight entries and $N(0,1)$ bias. Both cases use rank 8, width 4, $\alpha+\beta=.7$, batch size one and zero observation noise. The floor is shared, so subtracting it preserves risk differences and the within-condition risk ranking. The excursion factor uses the original population risk units. [Manuscript](https://openreview.net/pdf?id=Up11AQvPhV) · [Earlier rate pilot](LR_PILOT.md) · [Study plan](../results/reliable_rate_pilot/plan.json)

## How a path qualifies

Record the exact population risk $R_k$ after every successful update, including $R_0$. The primary event requires all four conditions:

1. All 256 updates complete with finite numerical results.
2. Every observed risk is at most $10\max(1,R_0)$, the Explorer's existing excursion convention.
3. The endpoint makes net progress, $R_{256}<R_0$.
4. Split steps 1–256 into four consecutive 64-step windows. Each of the last two window means must be below **both** $R_0$ and the first window mean.

The fourth condition measures a sustained reduction in level. It permits local increases and a fourth window above the third. Record the four means, number of increases and decreases, endpoint rebounds, isolated dips, finite excursions, first crossing and failure step separately. A failed path retains its complete finite prefix. Its terminal and full-horizon trend measurements are missing and it counts as a failed reliability trial. [Classifier](../src/sgd_reliability.py) · [Per-path classifications](../results/reliable_rate_pilot/runs.csv)

The research target was a success probability of at least **70%** over independent draws of initialization and training data. The tested-grid screen required a **one-sided 95% exact binomial lower bound** of at least .70. At 16 replicates this requires at least 15 successes. The same rule at 32 requires 28. We saved the highest qualifying rate, any gaps and the next tested rate. A qualifying neighbor on holdout is reported in its original role. Rates between observations and possible additional qualifying regions remain unresolved. A rate estimates mean final risk only when every replicate has a finite endpoint. Completed large excursions contribute to that mean. [Screen choices frozen before evaluation](../results/reliable_rate_pilot/frozen_screen.json) · [Rate summaries and component intervals](../results/reliable_rate_pilot/rates.csv)

## Fixed-budget outcomes

We screened 11 isotropic and 12 colored rates using common draws within each case. We froze the highest qualifying rate, the complete-cohort minimum-risk rate, the higher neighbor and the earlier toolkit selection, then evaluated their distinct rates on independent draws. In both cases the two new screen choices coincided, and each attained **31/32** joint successes on holdout. The higher neighbors also qualified. The following intervals for risk are pointwise approximate 95% Student intervals across complete replicates. The reliability limits are one-sided 95% exact bounds for each frozen rate.

| Held-out case | Matrix rate | Joint successes | Reliability lower bound | Mean final risk [95% interval] |
|---|---:|---:|---:|---:|
| Isotropic 16, screen winner | .01131 | 31/32 | .860 | .659 [.606, .712] |
| Isotropic 16, higher neighbor and earlier winner | .01600 | 30/32 | .816 | .624 [.574, .673] |
| Colored 32, earlier winner | .01131 | 31/32 | .860 | .703 [.661, .745] |
| Colored 32, screen winner | .01600 | 31/32 | .860 | .671 [.615, .727] |
| Colored 32, higher neighbor | .02263 | 29/32 | .775 | .688 [.599, .777] |

As a sensitivity check on the definition of “reliable,” holding the independent primary evaluation fixed and raising the required probability to 80% would still support .016 in both cases. The colored .02263 rate would become inconclusive. None of these five evaluations clears a 90% lower bound. The 70% target above was specified before collecting the primary trajectories. [Held-out role summaries](../results/reliable_rate_pilot/heldout_roles.csv)

At $d=16$ the earlier selection beat the new risk choice on held-out terminal risk. The paired difference for .016 minus .01131 was −.0358 [−.0623, −.0093]. At $d=32$ the same rate contrast was −.0323 [−.06445, −.00009]. The colored case's higher neighbor gave a paired risk difference of +.0171 [−.0291, .0632] versus the screen winner. These pointwise intervals are conditional on screening. Paired success differences and discordant counts are also recorded. [Paired held-out outcomes](../results/reliable_rate_pilot/paired_heldout.csv)

![Reliability, terminal risk and three prespecified replicate paths under each spectrum](../results/reliable_rate_pilot/reliable_progress.png)

Across the 528 main grid executions, 425 met the joint progress rule. Successful paths had a median of **126 upward steps in 256**, ranging from 61 to 144. Among completed paths, 25 improved at the endpoint without sustained reduction, 11 sustained a reduction but rebounded at the endpoint, and 13 showed only a temporary dip. There were 21 completed paths with large finite excursions and 51 nonfinite failures. All 51 had already crossed the finite excursion threshold. Counts pooled across deliberately varied rates describe this experiment's workload. [Every-step risks and signed bias mismatch](../results/reliable_rate_pilot/trajectories.csv.gz)

## Independent checks above the initial choices

After both higher neighbors passed, we froze four additional probes and used a third seed split. Each rate has 24 independent replicates paired across rates within its case. This follow-up used the remaining 96 executions of the original 630-path resource allowance. The intervals below are equal-tailed exact binomial intervals at 98.75% each, giving at least 95% simultaneous coverage across these four probes. No further rate selection was performed. [Follow-up plan and primary-run fingerprints](../results/reliable_boundary_check/plan.json)

| Case | Rate | Joint successes | Simultaneous interval | Nonfinite | Any finite excursion |
|---|---:|---:|---:|---:|---:|
| Isotropic 16 | .02263 | 18/24 | [.478, .928] | 0 | 1 |
| Isotropic 16 | .03200 | 4/24 | [.031, .430] | 7 | 9 |
| Colored 32 | .03200 | 17/24 | [.435, .903] | 0 | 5 |
| Colored 32 | .04525 | 2/24 | [.005, .324] | 0 | 15 |

The intermediate rates remain plausible on either side of the 70% target. The higher rate in each case fell below target even using the simultaneous bounds. All 24 colored runs at .04525 stayed finite, yet only two met the progress criterion and the complete-cohort mean risk reached $3.03\times10^{16}$. Merely checking whether arithmetic completed would give a misleading result here. [Follow-up rate estimates](../results/reliable_boundary_check/rates.csv) · [Follow-up trajectories](../results/reliable_boundary_check/trajectories.csv.gz)

## One-step descent and dimension

For each state, integrate the risk change over one new Gaussian observation. The result is a quartic in $\eta$. The reported boundary is the upper end of the **first connected interval of strict expected descent adjacent to zero**. The full coefficients are saved, so the expected change can also be evaluated at any specified rate. The coefficients include the bias and its interaction with the matrix update. [Exact moment derivation](SGD_CONDITIONAL_DESCENT.md) · [Coefficients and bounds for each state](../results/conditional_rate_pilot/states.csv)

We examined eight screen initializations per condition. On the two main cases we also evaluated the states reached after 64 and 256 updates at the earlier pilot's rate, fixed before the new screening. All 48 matched snapshots agreed with the every-step empirical records in risk and signed bias mismatch. Initial-only controls add both cross-combinations of dimension and spectrum, giving 64 state evaluations in total. The conditional boundary varies substantially with the state. For example, in the colored case its median was .02790 at initialization, .00306 at step 64 and .00617 at step 256. At $d=16$ only **two of eight initial states** had negative one-step expected drift at .016, while 30 of 32 independent SGD paths at that rate made reliable 256-step progress. These counts have different sampling units and answer different questions. [Exact drifts at the frozen rates](../results/conditional_rate_pilot/drift_at_frozen_rates.csv)

![State-specific one-step descent boundaries across initializations and along fixed reference paths](../results/conditional_rate_pilot/conditional_boundaries.png)

A sufficient condition for one-step conditional descent has matrix rate $c/(1+\operatorname{tr}\Sigma^2)$ on regions with bounded weighted student trace, risk and noise, fixed positive bias timescale and gradient energy bounded away from zero. For $\sigma_i=i^{-\beta}$ with $\beta>1/2$, the denominator stays bounded as $d$ grows. The computable moment bound is conservative. For colored 32 at initialization its median certified rate was .000872, compared with the exact conditional boundary median .02790. The paper's small-rate assumptions cover a multi-step learning curve. A stronger trajectory theorem would need control of how long the conditions persist and of rare excursions when they cease to hold. [Proof, explicit constants and stationary-state counterexample](SGD_SPECTRAL_DESCENT.md)

## Validation and cost

The starting branch passed all 401 existing tests. The extended branch passed **448 tests in 50.50 seconds** using `make test`, including the pre-existing optimizer, GF and UI suites. New tests cover quadrature against actual SGD updates, strict-descent root edge cases, complete and failed finite prefixes, temporary dips and rebounds, censored and nonmonotone reliability grids, exact and simultaneous intervals, and seed separation.

The six 32-step timing probes preceded the numerical study. The 528 primary trajectories took 4.17 seconds including summaries and plotting, followed by 96 additional trajectories in 0.71 seconds on the study host with one BLAS thread. The two experiments saved 128,406 and 23,781 finite risk observations, respectively. The finite prefixes and classifications were checked against the saved records, and four primary paths replayed exactly in risk and bias mismatch. All 64 conditional state calculations, their coefficients, and the drift summaries reproduced byte-for-byte on a separate replay. These runtimes describe the small experiments on this host. [Primary metadata](../results/reliable_rate_pilot/metadata.json) · [Boundary-check metadata](../results/reliable_boundary_check/metadata.json) · [Conditional design](../results/conditional_rate_pilot/design.json)

## Reproduction

From the project root, install the base requirements and select new output directories. The primary driver runs the short timing probe first. The boundary check records hashes of the primary run and uses new seeds. The conditional driver replays the earlier selected-rate paths through the existing optimizer to recover the weight states and checks them against the saved risks.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.reliable_rate_pilot --output results/my-reliable-pilot
python -m scripts.reliable_boundary_check --primary results/my-reliable-pilot --output results/my-boundary-check
python -m scripts.conditional_rate_pilot --empirical results/my-reliable-pilot --output results/my-conditional-pilot
```

Each stage uses a fresh directory. The study reached $d=32$ and 256 samples with a single teacher rank, student width, initialization law and bias convention. Confidence levels, window choices and excursion tolerance affect the largest supported rate. A single grid cannot establish a universal upper limit or rule out reliable regions beyond it.
