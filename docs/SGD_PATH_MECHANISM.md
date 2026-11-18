# Why online SGD can progress through steps with positive expected risk drift

At $d=32$ and $\beta=0.6$, the bias update accounts for most of the observed deterioration in final risk at the fastest tested matrix rate. At $\eta=0.032$, slowing the scalar step fourfold reduced mean final risk by 0.471 on the same 16 seeds. The bias-mismatch term contributed 0.455 of this reduction. At $\eta=0.02263$ with the original bias timescale, 15 of 16 paths met the 256-sample progress rule even though 86 of 128 sampled pre-update states had **positive** conditional expected risk change. The one-step certificate is mathematically valid and too conservative to explain these paths by itself.

## What the one-step proof establishes

Let $m=r_s$, $M=\Sigma^{1/2}WW^\top\Sigma^{1/2}/m$, and $S$ be the covariance-weighted, normalized teacher. Write $v=\operatorname{tr}M$, $e=b-v$, $F=\|M-S\|_F^2$, $B=e^2/2$, and $R=F+B$. The matrix learning rate is $\eta$ and the scalar rate is $\eta/\delta$. Conditional on the current state, the exact expected change $\mu_R$ is a quartic in $\eta$ whose linear coefficient is $-G$, with $G=\|\nabla_W R\|_F^2+e^2/\delta$. The independent audit derives all four coefficients by evaluating the updated prediction on a fresh Gaussian test observation. Separate calculations give the feature and bias contributions. Their order-four terms split in a two-to-one ratio because the order-two increment of $M$ has rank at most one. [Independent derivation and tests](SGD_PROOF_AUDIT.md) · [Component derivation](SGD_MULTISTEP_MECHANISM.md)

With upper bounds on $R,v$ and noise and a lower bound $G\ge g>0$, the audited theorem gives $\mu_R\le-\eta G/4$ for $0<\eta\le c/(1+\operatorname{tr}\Sigma^2)$. Here $c$ depends on those bounds, the raw factor $2/m$ and the bias timescale. Dimension also influences the distribution of the states at which the theorem is used. At standard initialization $\mathbb E v_0=\operatorname{tr}\Sigma/d$ and $\operatorname{Var}(v_0)=2\operatorname{tr}\Sigma^2/(m d^2)$. For a previously archived initialization in this model, the pointwise sufficient rate was 0.001051 and the first conditional descent boundary was 0.03465. The audit gives all constants and an explicit probability bound for initial states. [Constants and initialization example](SGD_PROOF_AUDIT.md)

A trajectory can reach states with small $G$ while sample gradients remain noisy. At a rank-constrained optimum with an eigengap and unresolved teacher modes, $G=0$ and the expected risk increases after every positive raw step. At an interpolating noiseless optimum, every sample gradient vanishes. These cases identify what any trajectory-level guarantee must say about residual noise and the part of parameter space it covers. [Counterexample and scope](SGD_PROOF_AUDIT.md)

## Paired bias intervention

The study used online Gaussian SGD, zero observation noise, $d=32$, $r=8$, $m=4$, $\alpha=0.7-0.6$, $\beta=0.6$, $W_{ij}\sim N(0,1/d)$ and independent $b\sim N(0,1)$. The rank-constrained risk floor is 0.149947 in every cell, the squared spectral mass of the four discarded weighted teacher modes. Each of 16 fresh replicate IDs supplies one initialization and one stream of 256 examples, shared across all eight conditions. The two scalar timescales were $\delta=0.05$ (original) and $\delta=0.20$ (fourfold slower). All rates, checkpoints and the subset for consecutive forecasts were fixed before examining the outputs. [Study design](SGD_MECHANISM_DESIGN.md) · [Full-precision inputs and seeds](../results/sgd_path_mechanism/plan.json)

| Matrix rate $\eta$ | Mean final $R$, original bias | Mean final $R$, slower bias | Paired change, slower minus original, 95% interval | Paths meeting progress rule, original / slower |
|---:|---:|---:|---:|---:|
| 0.01131 | 0.764 | 0.671 | −0.093 [−0.187, 0.002] | 15/16 · 16/16 |
| 0.01600 | 0.707 | 0.581 | −0.126 [−0.211, −0.040] | 15/16 · 16/16 |
| 0.02263 | 0.738 | 0.521 | −0.217 [−0.366, −0.068] | 15/16 · 16/16 |
| 0.03200 | 0.974 | 0.504 | −0.471 [−0.849, −0.093] | 12/16 · 16/16 |

The progress rule requires a finite path, no risk above $10\max(1,R_0)$, $R_{256}<R_0$, and mean risks in quarters three and four each below both $R_0$ and the first-quarter mean. All 128 paths finished without reaching the excursion limit. At 0.032, the paired success probability difference was +0.25 with a conservative 95% interval of [−0.180, 0.559]. Sixteen replicates resolve a change in achieved risk more clearly than a change in the probability of reliable progress. Each risk interval is a pointwise paired Student interval over independent replicate IDs. The binary interval uses the two discordant-pair proportions. The intervals have no adjustment across metrics or rates. [Condition summaries](../results/sgd_path_mechanism/rates.csv) · [Paired intervals](../results/sgd_path_mechanism/paired_bias.csv)

![Mean total, feature and bias-mismatch risks over all rates and both bias settings](../results/sgd_mechanism_analysis/risk_components.png)

At 0.032, the paired final change in $B$ was −0.455 [−0.836, −0.075], and the change in $F$ was −0.015 [−0.035, 0.004]. Averaging over all 256 post-update states gave a bias reduction of 0.240 [0.222, 0.258]. Slower bias reduced time-averaged $B$ at all four rates. The corresponding feature-risk intervals all included zero. Individual paths show why an endpoint can rebound even after sustained feature improvement.

![Paired replicate zero showing total risk and its two additive components at each update](../results/sgd_mechanism_analysis/paired_example.png)

## Where the local drift changes sign

At updates 0, 1, 8, 32, 64, 128, 192, 255 and 256 we evaluated the conditional quartic and its first strict-descent boundary on each actual state. The boundary is the endpoint of the interval connected to zero on which the expected change is negative. The roots use the computed float64 coefficients. The last checkpoint has a forecast and no observed successor.

| Update | Median boundary, original / slower bias | Median $G$, original / slower | Median $v$, original / slower |
|---:|---:|---:|---:|
| 0 | 0.02443 / 0.08779 | 12.222 / 3.219 | 0.236 / 0.236 |
| 32 | 0.01089 / 0.01677 | 4.581 / 0.427 | 0.303 / 0.313 |
| 128 | 0.01130 / 0.01955 | 3.277 / 0.463 | 0.626 / 0.651 |
| 256 | 0.01730 / 0.01048 | 4.185 / 0.244 | 1.056 / 1.026 |

These medians follow the paths run at $\eta=0.02263$. At later checkpoints, the two columns evaluate different states reached from the same paired initialization. The larger original $G$ is partly the explicit $e^2/\delta$ term. A large slope at zero can coexist with a small useful interval once the higher-order terms enter. At the very same state, changing the scalar timescale leaves the next feature update unchanged and changes the bias increment. Across the eight scheduled pre-update checkpoints on the original-bias paths, the mean one-step effect of slower bias on total drift was +0.0156 at $\eta=0.01131$ and −0.0947 at $\eta=0.032$. This gives a direct check of the trade-off between correcting an existing bias mismatch and introducing new sample noise. [Per-state quartics and counterfactuals](../results/sgd_path_mechanism/checkpoints.csv.gz) · [Per-replicate summary](../results/sgd_mechanism_analysis/theorem_and_potential.csv)

![Checkpoint medians of descent boundary and sufficient rate relative to the tested rate, weighted student trace, gradient energies and risk](../results/sgd_mechanism_analysis/checkpoint_diagnostics.png)

The predeclared diagnostic region was $R\le4,\ v\le2,\ G\ge0.05$. Of 32,896 recorded states, 32,463 satisfied all three inequalities. There were 388 low-energy states, 45 over the risk bound, and one over the trace bound, with one overlap. At least one diagnostic bound failed on 80 of 128 paths. None of the 1,024 nonterminal checkpoint rates fell inside its pointwise spectral certificate. The conditions can therefore hold at most times while the sufficient constant is still too small to certify the tested step.

## Expected increments versus realized progress

At $\eta=0.02263$, we also computed the exact component drifts **before every update** on the first eight replicates for each bias setting. Summing these gives the predictable part along the sampled states. Subtracting it from the realized change gives a martingale sum with conditional-mean-zero increments. Computing this sum requires the realized sequence of states. It is a different quantity from a 256-step forecast conditional only on initialization.

| $\delta$ | Component | Mean realized change | Mean sum of conditional drifts | Mean difference, realized minus predicted, 95% interval |
|---:|---|---:|---:|---:|
| 0.05 | Feature | −0.456 | −0.353 | −0.103 [−0.240, 0.034] |
| 0.05 | Bias | −0.084 | +0.417 | −0.501 [−5.759, 4.757] |
| 0.05 | Total | −0.540 | +0.064 | −0.604 [−5.790, 4.582] |
| 0.20 | Feature | −0.457 | −0.332 | −0.125 [−0.239, −0.011] |
| 0.20 | Bias | −0.415 | −0.603 | +0.188 [−0.788, 1.165] |
| 0.20 | Total | −0.872 | −0.935 | +0.063 [−0.871, 0.998] |

The bias component contributed most of the uncertainty in this comparison. At slower bias the feature change was more negative than its predicted sum on average, with a pointwise interval excluding zero. The related window-potential residual also excluded zero. These correlated comparisons use eight independent paths and can be sensitive to uncommon Gaussian samples. Across the larger sixteen-replicate cohort, the intervals for the mean total residual over the eight scheduled checkpoints included zero in all eight cells. [Consecutive predictions](../results/sgd_path_mechanism/drift_steps.csv.gz) · [Estimates and intervals](../results/sgd_mechanism_analysis/estimates.csv) · [Scheduled checkpoint agreement](../results/sgd_path_mechanism/drift_agreement.csv)

![Cumulative conditional and observed risk changes split by component and bias timescale](../results/sgd_mechanism_analysis/cumulative_drift.png)

An independent post-pilot check measured the mean update from a **fixed** state. We replayed replicate 0 at slower bias and $\eta=0.02263$, then drew 32,768 independent one-step continuations at update 0 and another 32,768 at update 128. The exact and Monte Carlo total-risk drifts were −0.271978 and −0.271430 (Monte Carlo SE 0.001188) initially, and −0.000627 and −0.000941 (SE 0.000350) at step 128. The six total, feature and bias comparisons were each within 1.52 Monte Carlo standard errors. This checks the local calculation in 32 dimensions. Estimating an unrestricted long-horizon mean with rare high-risk paths is a separate statistical problem. [Frozen-state checks, seeds and intervals](../results/sgd_mechanism_analysis/frozen_state_check.csv)

## A block-progress result worth pursuing

With weights fixed, write $s=\eta/\delta$ and let $q$ be the training residual. For this noiseless pilot, $\mathbb E_k q=-e$ and $\mathbb E_k q^2=2R$. The bias update obeys $\mathbb E_k B'=(1-s)^2B+s^2 F$. It damps existing mismatch and continually reinjects noise from residual feature error. For $0<s<2$, its equilibrium mean bias risk is $sF/(2-s)$. At $\eta=0.032$ the multiplier is 0.471 for the original timescale and 0.087 for slower bias. With moving weights there is an extra signed term $u_k$ coming from the change in $v$ on the same training example. This dependence prevents substituting the frozen formula directly into a path proof.

Let $V_{64}$ be the exact forecast of the mean risk over the next 64 updates with weights frozen. It is a known linear combination of $F$ and $B$ whose **one-step** drift on the coupled process is computable exactly. At $\eta=0.02263$ and original bias, 61 of the 86 scheduled states with positive total drift had negative drift of $V_{64}$. With slower bias the corresponding count was 49 of 66. Across actual 64-update windows the mean realized risk was below the frozen forecast by 0.072 and 0.051 respectively. The windows measure both weight motion and sample fluctuations. The repeated checkpoints are descriptive state counts, with 16 independent paths per condition. [Future windows](../results/sgd_mechanism_analysis/window_forecasts.csv) · [Drift counts](../results/sgd_mechanism_analysis/theorem_and_potential.csv)

The most valuable next result is a **localized 64-step progress bound for the original risk**. It would bound aggregate feature improvement from student overlap with the learnable teacher modes, propagate the signed trace-motion error through the bias recursion, and control both random fluctuations and the probability of leaving the region. The derived block identity isolates these terms. A stopped martingale bound converts a sufficiently negative cumulative drift into endpoint and late-window progress, allowing positive drift at some individual steps. Its constants require estimates of exit probabilities and conditional variances sufficiently sharp at the observed rates. Rare Gaussian jumps, the noise floor at rank mismatch, and the moving weighted trace are the outstanding obstacles. This pilot supplies measurements for such a proof at one dimension and one horizon. [Exact block identity, worked example and proposed theorem](SGD_MULTISTEP_MECHANISM.md)

## Reproduction and validation

Use Python 3.13 in the repository environment. The pilot enforces one thread per numerical library and checks a small timing probe before scheduling its eight conditions. On the recorded arm64 machine the projected cost was 18.0 seconds and the simulation and data export took 11.6 seconds. The following commands use fresh output directories. Analysis and plotting read the saved tables and can be rerun independently. [Environment and timings](../results/sgd_path_mechanism/metadata.json)

~~~bash
git switch feature/sgd-pathwise-mechanism
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.sgd_path_mechanism --output results/my-path-study
python -m scripts.verify_sgd_path_mechanism results/my-path-study
python -m scripts.report_sgd_mechanism --input results/my-path-study --output results/my-path-figures
python -m scripts.check_mechanism_frozen_states --source results/my-path-study --output results/my-path-figures/frozen_state_check.csv
make test
~~~

The baseline suite passed all 448 tests. The extended suite passed 474, including independent Gaussian quadrature, column replication and bias-timescale checks, rank-constrained stationary states, component drift, seed pairing, finite prefixes, and cumulative drift accounting. An independent replay through the existing Optimizer Explorer reproduced the population risk and signed bias mismatch at **all 32,896 states exactly**. Against dense reference calculations the maximum absolute discrepancies were $5.6\times10^{-16}$ for feature risk, $1.8\times10^{-15}$ for bias risk, and $1.14\times10^{-13}$ for total gradient energy. All 1,152 scheduled forecasts and 4,096 consecutive forecasts were finite. [Independent replay results](../results/sgd_path_mechanism/verification.json)
