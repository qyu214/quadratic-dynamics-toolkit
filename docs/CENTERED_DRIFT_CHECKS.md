# Independent numerical checks of the exact-centered drift

The tests start from the existing production centered gradient computed on one Gaussian example. For each sampled gradient $g$, write $U=\Sigma^{1/2}W/\sqrt{r_s}$, $V=\Sigma^{1/2}g/\sqrt{r_s}$, $A=UU^\top-\Sigma^{1/2}H\Sigma^{1/2}$, $L=UV^\top+VU^\top$ and $K=VV^\top$. The residual after the update is $A-\eta L+\eta^2K$. Expansion in the raw matrix learning rate gives the sample coefficients below.

$$
-2\langle A,L\rangle,\quad \|L\|_F^2+2\langle A,K\rangle,\quad
-2\langle L,K\rangle,\quad \|K\|_F^2 .
$$

We integrated these four sample quantities directly. Independently, at each quadrature node we passed the gradient to the production SGD matrix update, evaluated the dense feature risk at the updated weights, and integrated the change. The centered sample gradient has degree at most four in the standard Gaussian inputs. All four coefficients and the actual post-update risk therefore have input degree at most sixteen. Nine Gauss–Hermite nodes per input coordinate integrate through degree seventeen. An optional independent Gaussian observation noise enters $g$ linearly, so three nodes integrate its powers through degree four. This oracle uses neither the moment engine nor the combinations of trace contractions used by the drift implementation.

### Scalar identity and stationary cases

For one input with variance $\lambda$ and one student weight $w$, put $D=w^2-H$, $a=2\lambda^2D$ and $Y=z^2-1$ for $z\sim N(0,1)$. Without observation noise the exact sample update is $w'=w(1-\eta aY^2)$. The four coefficients of $\mathbb E[\lambda^2((w')^2-H)^2]-\lambda^2D^2$ have the common factors $\lambda^2a^j\mathbb E[Y^{2j}]$ multiplied by $-4w^2D$, $2w^2D+4w^4$, $-4w^4$ and $w^4$, respectively. Integer binomial sums and Gaussian even moments evaluate these factors directly. The scalar test covers both signs of $D$ and a residual of magnitude $2^{-18}$, with relative tolerance $5\times10^{-13}$ and zero absolute tolerance.

At a noiseless interpolating state or at $W=0$, the sample gradient vanishes and the conditional drift is identically zero. An interpolating state with nonzero $W$ and independent label noise can have $G=0$ and positive $C_2,C_4$. Tests verify the strict connected boundary is zero in these cases. The matrix quadrature fixtures include full-rank and rank-deficient teachers, rectangular students, a student Gram with nonzero off-diagonals and observation noise. Direct updated risks switch signs immediately to either side of the computed positive boundary in all four nondegenerate fixtures.

### Frozen-state measurements

The saved example fixes $W$ with rows $(0.6,-0.2,0.15)$ and $(0.4,0.8,-0.3)$, $\lambda=(1,0.38)$ and $H=\mathrm{diag}(1,0)$. At these weights the connected boundary is **0.0539787774377**. The negative quadratic coefficient in this example shows why retaining the residual–gradient covariance contractions matters. [State, boundary and quadrature values](../results/centered_drift_mechanisms/validation/validation.json)

| Quantity | Exact moments | Actual-update quadrature or sample-coefficient quadrature | Importance MC mean | Approximate 95% interval |
|---|---:|---:|---:|---:|
| $-G$ | −0.556945 | −0.556945 | −0.556633 | [−0.562646, −0.550620] |
| $C_2$ | −3.58437 | −3.58437 | −3.58480 | [−3.64495, −3.52464] |
| $C_3$ | 101.069 | 101.069 | 101.817 | [99.487, 104.147] |
| $C_4$ | 2898.93 | 2898.93 | 2922.11 | [2830.52, 3013.70] |
| Drift at $0.5\,\eta_*$ | −0.0141174 | −0.0141174 | −0.0140823 | [−0.0142846, −0.0138799] |
| Drift at $1.25\,\eta_*$ | 0.0372349 | 0.0372349 | 0.0379641 | [0.0354765, 0.0404517] |

The two Monte Carlo estimators each use 32 independent blocks of 4096 draws. The first uses ordinary $N(0,I)$ draws. The second samples $Q=\tfrac12N(0,I)+\tfrac12N(0,4I)$, multiplying each observation by the target density divided by the proposal density. This gives unbiased estimates under the original covariance, without normalizing the weights by their realized sum. Each stochastic drift entry uses the risk of a direct update. The intervals use the across-block sample standard deviation and the Student $t_{31}$ quantile. Estimates of different quantities within a method share draws.

Rare Gaussian draws strongly affect the higher powers. Ordinary Monte Carlo estimated $C_4$ as 2172 with an empirical standard error of 482. Integrating the resulting degree-thirty-two second moment with 17 Gauss–Hermite nodes per input gives a true standard error of 2129 for this sample size. The ordinary 95% interval for drift at $1.25\eta_*$ included zero. The importance calculation resolved its sign here. Quadrature supplies the decisive sign and accuracy check; the Monte Carlo intervals quantify sampling variability in these two realized pilots. [All estimates](../results/centered_drift_mechanisms/validation/mc_summary.csv) · [Independent block means](../results/centered_drift_mechanisms/validation/mc_blocks.csv)

### Reproduction

From the root of the research worktree, run the following commands. The validation driver requires a new output directory to preserve archived results.

```bash
python -m pytest -q tests/test_centered_drift.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m scripts.validate_centered_drift --output /tmp/centered-drift-validation
```
