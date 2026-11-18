# What governs step-size stability in exact-centered online SGD?

Two models can have the same dimension, largest covariance eigenvalue, trace and squared trace and still give **opposite expected risk changes at the same learning rate**. Once the student has nonzero tail rows, even matching the entire covariance spectrum, the weighted teacher and student, the initial feature risk and the population gradient energy can leave different boundaries. The mixed contractions of the residual, covariance and student determine the drift.

## Proved identities and counterexamples

* **The one-step calculation is state dependent.** With $m=r_s$, $U=\Sigma^{1/2}W/\sqrt m$, $A=UU^\top-\Sigma H$ and $q=z^\top Az-\mathrm{tr}(A)$ for a noiseless example, the centered gradient is $g=(2/m)q(xx^\top-\Sigma)W$. Put $V=\Sigma^{1/2}g/\sqrt m$, $L=UV^\top+VU^\top$ and $K=VV^\top$. The updated residual is $A-\eta L+\eta^2 K$. Squaring gives $-G=-\|\nabla F\|^2$, $C_2=\mathbb E[\|L\|^2+2\langle A,K\rangle]$, $C_3=-2\mathbb E\langle L,K\rangle$ and $C_4=\mathbb E\|K\|^2$, conditional on $W$. The implementation expands these into Gaussian quadratic-form moments, including the covariance terms from differentiating the centered prediction. The note gives each matrix product and the first connected strict-descent root convention. [Derivation and implementation](CENTERED_DRIFT_MATH.md)
* **One-step tail injection is sign definite.** Start with both student and teacher supported on a common head. Population GF leaves this subspace invariant for every padded covariance. A single SGD update produces whitened tail rows $-v_J a^\top$, where $v_j=\lambda_jz_j$ and $a=2\eta q W_h^\top x_h/(m\sqrt m)$. Conditional on the head sample, the extra expected risk is $2s_2\|U'_h a\|^2+(s_2^2+2s_4)\|a\|^4$, with $s_p=\sum_{j\in J}\lambda_j^p$. The two squared block residuals are nonnegative even before averaging. [Padding identity, exact sign certificates and active-tail construction](CENTERED_SPECTRAL_WITNESS.md)
* **A third tail moment enters after two updates.** Two initially head-supported models with equal $s_2,s_4$ have the same entire first-step quartic. Their second-step expected feature risks can differ. With $s_2$ fixed, the leading difference at order $\eta^3$ is proportional to $-(s_{3,a}-s_{3,b})$ times an explicit nonnegative head contraction. The derivation and independent two-sample quadrature make the state and width dependence explicit. This is a fixed-two-step expansion about zero rate. [Two-step proposition and checks](CENTERED_DRIFT_MATH.md#a-third-tail-moment-appears-after-two-steps)
* **Rare samples obstruct global mean descent.** Already in the noiseless scalar model, from any nonabsorbing state, every positive constant rate gives $\mathbb EF(w_n)\to\infty$ as $n\to\infty$. A sufficiently large first draw can reach a region of cubic weight growth. A sequence of independent events with exponentially decreasing probability then gives a super-exponentially growing contribution to the mean. Each finite-horizon expectation exists. This result concerns an infinite-horizon mean in one dimension. [Scalar proof](CENTERED_DRIFT_RARE_PATHS.md)

### A concrete sign reversal

Fix the head eigenvalues $(1,0.75)$, normalized teacher entries $(0.8,0.8)$, and a common width-two student with zero tail. Both padded models have dimension five, largest eigenvalue one, $\mathrm{tr}(\Sigma)=3.22$ and $\mathrm{tr}(\Sigma^2)=2.6284$.

| Tail eigenvalues | $s_4$ | First connected descent boundary | Conditional $\mathbb E\Delta F$ at $\eta=0.03301$ |
|---|---:|---:|---:|
| $(0.01,0.73,0.73)$, spread | 0.56796483 | 0.0330240611 | $-2.7592\times10^{-5}$ |
| $(0.25,0.25,0.97)$, spike | 0.89310531 | 0.0330000950 | $+1.9467\times10^{-5}$ |

The head-only boundary is 0.0351159983. In the two padded states, only $C_4$ changes. Exact rational sign certificates and direct Gaussian integration establish the small separation. In a second example with active tail rows the covariances are isospectral. Holding the whitened student fixed by rescaling the raw weights preserves $F=0.7568$ and $G=0.53008384$. The two boundaries straddle $\eta=0.0283$. The swap changes which student direction is exposed to which covariance eigenvalue. [States, coefficients, numerical roots and risk changes](../results/centered_drift_mechanisms/spectral/boundaries.csv)

A separate rank-one witness illustrates the limitation of knowing even the whole local quartic. At half the common initial boundary, both models' expected risks fall from 0.4096 to 0.397908 after one step. After two steps they reach 10.179119 and 10.201843. These are unconditional means from degree-exact two-draw Gaussian quadrature evaluated in float64. Increasing the quadrature order changed each result by less than $2\times10^{-13}$. The calculation includes rare large gradients missed by short ordinary simulations. [Two-step data and quadrature orders](../results/centered_drift_mechanisms/two_step_witness.json)

![Initial descent boundaries and the sign reversal between two matched spectra](../results/centered_drift_mechanisms/spectral/boundaries.png)

### Independent checks

The coefficient oracle integrates the production sample-gradient update and dense population objective. Nine Gaussian nodes per input coordinate integrate its degree-sixteen polynomial. Full-rank, rank-deficient, interpolating, noisy and scalar fixtures check the coefficients and signs. In an independent two-dimensional fixture the boundary was 0.0539787774. Actual-update quadrature gave mean changes of −0.0141174 and +0.0372349 at half and 1.25 times that boundary. An importance-weighted Monte Carlo run with 32 independent blocks of 4,096 draws resolved both signs. Ordinary Gaussian Monte Carlo underestimated the standard error for $C_4$ in the same fixture. [Quadrature and Monte Carlo results](CENTERED_DRIFT_CHECKS.md)

## What the paired trajectories showed

The smoke run used two replicate IDs and finished in 0.39 seconds. The subsequent pilot used **12 independent replicate IDs**, two initializations, three spectra and two raw matrix rates, producing 144 paths in 2.72 seconds on one BLAS thread. The paths include 7,056 risk observations and 720 exact drift checkpoints. Both rates share the same independent initialization and data streams by replicate. The head stream and noiseless teacher labels are identical across dimensions. The tail stream is independent of the head and shared across the two padded arms. The deterministic head start is held fixed across replicates. In the standard initialization control every entry has law $N(0,1/d)$, with common standardized Gaussian rows across dimensions. It has nonzero initial tail weights and the head scale changes with dimension. [Design](../results/centered_drift_mechanisms/pilot/design.json) · [Exact starting models](../results/centered_drift_mechanisms/pilot/models.json)

The two rates, 0.01 and 0.04, bracket the deterministic initial boundaries. At fixed toolkit GF time $t=0.32$, $t=k\eta/m$ gives 64 and 16 online updates respectively. At fixed sample budget each rate gets 32 updates, reaching $t=0.16$ and $0.64$. Each stochastic path is compared with GF from its own initial weights. At the deterministic start, maximum padded/head GF risk disagreement on the pilot's output grids was $2.3\times10^{-11}$ or less.

| Start on spike spectrum | Rate | Median risk at 32 samples | Reliable at 32 samples (95% exact interval) | Median absolute GF tracking error at $t=0.32$ | Reliable at $t=0.32$ |
|---|---:|---:|---|---:|---:|
| Head-supported | 0.01 | 0.4130 | 12/12 [0.735, 1] | 0.0663 | 12/12 |
| Head-supported | 0.04 | 0.1865 | 11/12 [0.615, 0.998] | 0.1321 | 12/12 |
| Standard Gaussian | 0.01 | 0.6290 | 10/12 [0.516, 0.979] | 0.0434 | 11/12 |
| Standard Gaussian | 0.04 | 0.6161 | 7/12 [0.277, 0.848] | 0.1604 | 9/12 |

The existing reliability rule scores the designated horizon. It requires a finite path, peak $F\le10\max(1,F_0)$, $F_k<F_0$, and mean risks in the third and fourth quarters each below the smaller of $F_0$ and the first-quarter mean. Upward individual steps are allowed. The table gives pointwise Clopper–Pearson intervals over independent replicate IDs. Outcomes at the two rates, across models, and at the two horizons reuse the paired samples. In the controlled spike arm, all 12 final risks fell below their initial values at both rates. At 0.04 one trajectory reached risk 36.4 during the 32 steps. Every pilot path remained finite. [All conditions and intervals](../results/centered_drift_mechanisms/pilot/summary.csv) · [Per-path outcomes](../results/centered_drift_mechanisms/pilot/endpoints.csv)

![SGD risk and matched population GF at fixed time and fixed samples](../results/centered_drift_mechanisms/figures/matched_tracking.png)

**What the first-step prediction captures.** At the controlled spike start, each of the 12 first draws increased the padded-minus-head risk at both rates. At 0.04, the exact expected extra risk was 0.007327. The paired sample mean was only 0.000208. Looking at the padded model alone, its expected first risk change was +0.019797, yet all 12 realized changes were negative and averaged −0.012488. Twelve ordinary paths do not resolve this rare-event-sensitive expectation. The small pilot supports the pointwise injection mechanism and measures its typical size.

**Where the prediction stops.** At step 32 and rate 0.04 the padded-minus-head risk was positive in 10/12 spike pairs and 11/12 spread pairs. It reversed sign in the other pairs. Once the tail is active, the difference is exactly its nonnegative cross/tail block risk **plus** the change in the head block relative to the unpadded run. In spike replicate 2 those terms were +0.18176 and −0.23481, giving net −0.05305. At the same rate the median spike boundary fell from 0.03300 to 0.02614, median population gradient energy fell from 0.7311 to 0.3933, and median weighted tail trace rose from zero to 0.00606. Columns for the full quartic, its predicted change and the next realized change are saved at each measured checkpoint, with the next change blank at the path endpoint. [Checkpoint diagnostics](../results/centered_drift_mechanisms/pilot/checkpoints.csv) · [Matched block differences](../results/centered_drift_mechanisms/pilot/padding_pairs.csv)

![Local descent boundaries and the two contributions to paired feature risk](../results/centered_drift_mechanisms/figures/padding_progress.png)

**Empirical hypothesis.** The relative alignment of activated tail rows and head error helps explain why similar initial mean-drift boundaries can yield different path risks. The common-GF-time comparisons favor 0.01 for tracking in the two spike cohorts. The fixed-budget median risks favor 0.04 in those same cohorts. The 12 pairs give little precision for differences in failure probability or for the tiny separation between the spread and spike initial boundaries. The pilot does not identify an optimal rate, a reliable-rate boundary, or a dimension scaling law.

## One tractable next theorem

Prove a **stopped finite-time tail-fluctuation limit** for this head-supported model, at fixed dimensions and finite raw time $\tau=k\eta$. Take a compact tube around the centered head GF with bounded derivatives. Stop SGD on first exit. Show the exit probability tends to zero as $\eta\downarrow0$, and identify the Gaussian limit of each $W_{j,k}/\sqrt\eta$ on this time window. This would predict a measurable multi-step quantity, the weighted tail trace, and separate early injection from subsequent damping.

The linearization gives a candidate covariance equation. Write $B=W_h^\top\Sigma_hW_h$ along head GF, $\ell=W_h^\top x_h$, and let $P_j$ denote the covariance of the limiting rescaled tail row treated as a column. At a zero-tail head state the derivative of $-\nabla F$ in row $j$ is $-(4\lambda_j/m^2)B$ and that row's sample-gradient covariance is $(4\lambda_j/m^2)\mathbb E[q^2\ell\ell^\top]$. These computations suggest

$$
P'_j=-\frac{4\lambda_j}{m^2}(B P_j+P_j B)
+\frac{4\lambda_j}{m^2}\mathbb E[q^2\ell\ell^\top],\qquad P_j(0)=0.
$$

Distinct tail rows have zero instantaneous cross-covariance at the head. Justifying this linearization along the stochastic paths, bounding overshoots at exit, and controlling moments of the rescaled *stopped* errors are the outstanding steps. With such moment control the expected weighted tail trace divided by $\eta$ would approach $m^{-1}\sum_j\lambda_j\mathrm{tr}(P_j)$. Its initial derivative depends on $s_2$, and its later evolution weights each tail eigenvalue through its own damping. This is a proposed finite-window result. Extending it to growing dimension, long horizons, or an unconditional risk guarantee would require additional estimates.

## Reproduce

From the research branch, use the existing numerical environment. Each simulation command writes a fresh directory. SymPy 1.14 is needed only to regenerate the optional rational sign certificates. The numerical witness command runs without that flag.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.validate_centered_drift --output scratch/centered-validation
python -m scripts.centered_spectral_witness --exact-signs --output scratch/centered-spectral
python -m scripts.centered_two_step_witness
python -m scripts.centered_drift_paths --design smoke --output scratch/centered-smoke
python -m scripts.centered_drift_paths --design pilot --output scratch/centered-pilot
python -m scripts.plot_centered_drift_paths scratch/centered-pilot --output scratch/centered-figures
make test
```

The path bundle saves exact risk at every finite iterate, replicate identifiers, weight fingerprints, checkpoints, both horizon classifications, the model arrays, seed and threading settings, and the code revision. Numeric pilot outputs, validation tables, spectral data and sign certificates reproduced byte for byte in the tested environment. The raw learning rate is the multiplier of the existing centered sample gradient throughout.

The parent branch passed all 593 tests before development. The completed research branch passed all 617, including 24 new checks covering centered quadrature, noise and rank degeneracies, spectral matching, two-update expectations, paired initialization and deterministic replay. All production optimizer, gradient-flow and Streamlit implementation files match the parent revision.
