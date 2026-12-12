# Experimental mini-batch SGD: mathematical conventions

This optional extension starts from PR #5 (`0cbb423`). It imports the validated
Gaussian model, normalization, initialization, population-risk evaluator and GF
solver. It does not alter them. The experimental entry point is
`python -m src.sgd_experiments`; the existing GF CLI and Streamlit UI remain GF.

## Sample loss and its expectation

Write `m = rs`, `Sigma = diag(i^(-beta))`, and

$$
B=\operatorname{diag}(i^{-\alpha}\mathbf1_{i\le r})/Z_r,
\quad Z_r^2=\sum_{i=1}^{r}i^{-2(\alpha+\beta)}.
$$

Use the existing full student matrix `W` of shape `(d,m)`, trainable bias `b`,
and the following fresh observations and prediction:

$$
x\sim N(0,\Sigma),\quad \epsilon\sim N(0,\sigma^2),\quad
y=x^TBx-\operatorname{tr}(\Sigma B)+\epsilon,
\quad f_{W,b}(x)=\|W^Tx\|^2/m-b.
$$

Noise is independent of covariates, initialization and previous samples.
`noise_std` means **sigma**, not its variance. The teacher is centered using its
known population trace, never a mini-batch estimate. Define

$$
G=WW^T/m,\quad A=G-B,\quad e=b-\operatorname{tr}(\Sigma G),\quad
q=f-y=(x^TAx-\operatorname{tr}(\Sigma A))-e-\epsilon.
$$

The sample loss is `ell = q^2/2`. For Gaussian x, expansion of the fourth moment
gives `Var(x^T A x) = 2 tr(A Sigma A Sigma)`. The centered quadratic, constant
bias error and independent zero-mean noise have zero cross terms. Therefore

$$
\mathbb E[\ell]
=\|\Sigma^{1/2}(G-B)\Sigma^{1/2}\|_F^2+e^2/2+\sigma^2/2
=R(W,b)+\sigma^2/2.
$$

`R` is exactly the repository's main-text population excess-risk convention.
The sample-loss factor is **1/2**, with no additional Appendix factor of 1/4.
`population_risk` in all outputs remains this noise-free R. The separate
`expected_noisy_loss` adds sigma^2/2; it is an exact expectation, not the last
mini-batch's training loss. The representational rank floor remains the existing
tail sum; the corresponding noisy half-squared-loss floor adds sigma^2/2.

## Gradients and their unbiasedness

For one observation,

$$
\nabla_W\ell=(2/m)q\,x(x^TW),\qquad \partial_b\ell=-q.
$$

For batch size n, the implementation uses the **mean**:

$$
\widehat{g}_W={2\over mn}X^T\operatorname{diag}(q)XW,
\qquad \widehat{g}_b=-{1\over n}\sum_j q_j.
$$

All gradients are computed at the same pre-update W,b. No dense d-by-d Gram
matrix is formed. Gaussian fourth moments also give

$$
\mathbb E[(x^TAx)xx^T]=2\Sigma A\Sigma+
\operatorname{tr}(\Sigma A)\Sigma.
$$

Consequently `E[q xx^T] = 2 Sigma A Sigma - e Sigma`, so

$$
\mathbb E[\widehat{g}_W]={4\over m}\Sigma A\Sigma W
-{2e\over m}\Sigma W=\nabla_W R,\qquad
\mathbb E[\widehat{g}_b]=e=\partial_bR.
$$

These expectations are conditional on the current state. Fresh independent
batches make the gradient error a martingale difference. Independent observation
noise changes variance, not the population drift or teacher normalization.

## GF time and stability

The existing GF is `W'=-m grad_W R`, `b'=-grad_b R/delta`. Define the configurable
`learning_rate = h` as an increment of **GF time** and update

$$
W_{k+1}=W_k-hm\widehat{g}_{W,k},\qquad
b_{k+1}=b_k-(h/\delta)\widehat{g}_{b,k},\qquad t_k=kh.
$$

Thus the actual weight and bias learning rates are h*m and h/delta, respectively.
The mean increment at a fixed state is the explicit Euler increment of the
validated GF. Batch averaging already accounts for n: time is **not** kh/n or
kh*n. Samples processed are k*n and are recorded separately. Smaller h at fixed
time consumes more batches. These comparisons concern dynamics, not equal work.

Matched initialization does not make finite-h SGD equal GF. Deterministic
discretization and accumulated sampling noise both matter. In a bounded,
finite-time regime, an Euler drift error of order h and a stochastic fluctuation
scale of order sqrt(h/n) motivate checking several rates and batches. This is
not a proved global convergence rate for this nonconvex process, nor a scaling-law
fit supplied by this extension. Individual trajectories need not approach GF
monotonically as h decreases.

Even the fixed-W mean bias recursion has multiplier `1-h/delta`; its scalar
stability interval is `0<h<2*delta`. The code warns outside that interval. This
bound is **not sufficient** for the coupled stochastic system. Gaussian inputs
are unbounded, and large gradients can destabilize a seemingly modest rate.
The implementation stops on detected overflow/nonfinite states or observations,
with the failing step in metadata. It does not clip, adapt h, retry, or silently
discard a failed replicate. Finite but inaccurate/exploding trajectories can
still occur and require inspecting risk and comparison errors.

## Reproducibility and storage

Initialization exactly reuses `SeedSequence([model.seed,d,rs,replicate])` and the
existing weight/bias functions. Batch streams use
`SeedSequence([sgd.seed,d,rs,replicate,0x534744,stream])` with stream 0 for x and 1
for noise. Changing observation noise does not change covariates. Changing saved
output frequency does not consume random numbers or alter updates. The same
batch seed pairs different rates by **iteration**, not by physical GF time.

The runner saves initial-state hashes, all seed sequences, complete settings,
versions/source revision, diagnostics, exact risks and bias mismatches, paired
SGD-minus-GF errors, summary statistics and PNG/PDF figures. GF is evaluated at
the union of the actual saved SGD times, without interpolating SGD iterates.
In `src.sgd_experiments`, all compared SGD configurations must end at the same
effective GF time. The separate [spectral research study](SGD_SPECTRAL_STUDY.md)
also supports a fixed-sample-budget protocol: endpoints then have different
times `t=h*N/batch`, and GF is a drift guide rather than a sample-cost competitor.

Only current weights, batches and scalar trajectories are retained; the final
weights are available from the Python solver return value. No checkpoint/resume,
finite training dataset, epochs, momentum, learning-rate schedule, parallel/HPC
executor or SGD UI is implemented. The experimental runner is separate so the
validated GF output schema and UI cannot accidentally interpret SGD as GF.
