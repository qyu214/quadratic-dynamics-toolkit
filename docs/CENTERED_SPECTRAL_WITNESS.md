# Spectral counterexamples for a single exact-centered SGD update

One pair of five-dimensional models has the same head, teacher, initialization, largest eigenvalue, covariance trace and trace of the square. At the raw matrix rate 0.03301, one model has negative expected feature-risk drift and the other has positive drift. A second pair with activated tail rows agrees on **every** covariance power sum, the full whitened student, the weighted teacher, feature risk and gradient energy. Its expected drifts have opposite signs at 0.0283. Both separations admit exact rational sign certificates. These are statements conditional on the specified current weight matrix.

## Padding a fixed head

Write $m=r_s$, $U=\Sigma^{1/2}W/\sqrt m$, $D=\Sigma^{1/2}H\Sigma^{1/2}$, $A=UU^\top-D$ and $F=\|A\|_F^2$. The controlled head has $m=2$ and

$$
\Sigma_h=\operatorname{diag}(1,0.75),\quad
H_h=\operatorname{diag}(0.8,0.8),\quad
W_h=\begin{pmatrix}0.6&-0.2\\0.3&0.5\end{pmatrix}.
$$

Every tail eigenvalue is strictly positive. Pad $H_h$ and $W_h$ with zeros, preserving the normalized weighted signal $(0.8,0.6)$ and $\|D\|_F=1$. The feature risk at initialization is 0.58565625. Throughout the zero-tail subspace the centered toolkit GF velocity is $-4\Sigma^{1/2}A\Sigma^{1/2}W$. Its head rows equal the original head velocity, and the tail rows vanish. Uniqueness of the polynomial ODE embeds the whole head GF solution over its existence interval. The integrated head and padded risk curves agreed to $6.14\times10^{-13}$ or better over 13 output times in $[0,1]$. [GF and padding checks](../results/centered_drift_mechanisms/spectral/padding_checks.csv)

### The exact tail cost

Condition on the head example $x_h$ and its label noise. Write $q$ for the centered residual, $g_h=(2/m)q(x_hx_h^\top-\Sigma_h)W_h$ and $L_h=\Sigma_h^{1/2}g_h/\sqrt m$. Put

$$
a_0=\frac{2q}{m\sqrt m}W_h^\top x_h,\qquad
v_j=\lambda_j z_j,\qquad
s_k=\sum_{j\in J}\lambda_j^k.
$$

Couple the head example in the smaller and padded models. Their first SGD head update is identical. The new whitened tail has rows $-\eta v_j a_0^\top$. Since the teacher has no tail blocks, both cross blocks of the updated residual contribute equally, and the squared tail block contributes $\eta^4\|a_0\|^4\|v\|^4$. Independence gives $E\|v\|^2=s_2$ and $E\|v\|^4=s_2^2+2s_4$. The extra conditional expected risk is exactly

$$
2\eta^2s_2\big\|(U_h-\eta L_h)a_0\big\|^2
+\eta^4(s_2^2+2s_4)\|a_0\|^4 .
$$

This expectation is over the tail example alone. For an individual coupled example, replace $s_2$ and $s_2^2+2s_4$ by $\|v\|^2$ and $\|v\|^4$, respectively. Averaging over head data recovers the entire difference of the padded and unpadded drift quartics. Tests compare the conditional formula with actual centered updates using three-point Gaussian quadrature per tail coordinate. A separate nine-point quadrature per head coordinate recovers the padded quartic coefficients by adding the expected injection to the head quartic. The largest absolute discrepancy across the five head-supported states is $2.05\times10^{-11}$ on coefficients of order $10^4$. [Original padding calculation](CENTERED_SGD_MATH.md) · [Numerical checks](../tests/test_centered_padding.py)

### Two trace-matched constructions

| Tail covariance eigenvalues | $s_2$ | $s_4$ | First strict-descent boundary |
|---|---:|---:|---:|
| Empty | 0 | 0 | 0.03511599829 |
| Spread $(1,73,73)/100$ | 1.0659 | 0.56796483 | 0.03302406110 |
| Spike $(25,25,97)/100$ | 1.0659 | 0.89310531 | 0.03300009499 |
| Coordinatewise square root of Spread | 1.47 | 1.0659 | 0.03228742544 |
| Coordinatewise square root of Spike | 1.47 | 1.0659 | 0.03228742544 |

For Spread and Spike, both integer triples sum to 147 and both squared sums are 10659. The full covariances have $\lambda_{\max}=1$, $\mathrm{tr}\,\Sigma=3.22$ and $\mathrm{tr}\,\Sigma^2=2.6284$. The injection identity makes the coefficients through cubic order identical. At every positive rate, increasing $s_4$ at fixed $s_2$ increases drift by $2\eta^4\Delta s_4\,E\|a_0\|^4>0$. Here $G>0$ and $C_4>0$, so both strict-descent intervals start at zero and have finite endpoints. At the Spread endpoint Spike already has positive drift. Continuity therefore places the first Spike boundary strictly earlier. At $\eta=0.03301$, updated-risk quadrature gives **$-2.7592051\times10^{-5}$** for Spread and **$+1.9467063\times10^{-5}$** for Spike. The separation is small and deterministic.

Taking coordinatewise square roots of the first pair instead preserves both $s_2$ and $s_4$. The difference in trace is approximately 0.176. At any head-supported state these two spectra have the same entire first-step drift polynomial. This sufficiency follows directly from the injection identity. Once the tail carries weight, both $q$ and the updated head can depend on the tail sample.

![First connected descent boundaries and expected drift at the separating rates](../results/centered_drift_mechanisms/spectral/boundaries.png)

## Isospectral example with active tail rows

Keep the same head covariance and weighted teacher, then choose a new state whose whitened student has columns $0.4(1,0,1,0,0)^\top$ and $0.4(0,1,0,0,1)^\top$. Assign the tail eigenvalues in order $(0.25,0.25,0.97)$ or $(0.97,0.25,0.25)$. Set $W=\sqrt m\,\Sigma^{-1/2}U$ separately so the whitened state stays fixed. This pair describes two diagnostic states; it carries no assumption about how frequently a stochastic trajectory reaches them.

Permuting eigenvalues preserves all covariance power sums and the top eigenvalue. The common $U$ and $D$ give identical $A$ and $F=0.7568$. The gradient energy obeys $G=(16/m)\sum_i\lambda_i\|(AU)_i\|^2$. Here $U^\top U=0.32I$ and the two exchanged active tail rows have equal norm. Since $(AU)_i=U_i(U^\top U)$ on the tail, even $G=0.53008384$ is fixed. The quadratic through quartic drift terms can still change.

| Covariance on first active tail row | $C_2$ | $C_3$ | $C_4$ | First boundary | Drift at 0.0283 |
|---|---:|---:|---:|---:|---:|
| 0.25 | 1.266617 | 303.92661 | 11475.75813 | 0.02809744833 | $+0.00026243723$ |
| 0.97 | 1.002340 | 296.33860 | 11289.42607 | 0.02848845037 | $-0.00024072081$ |

The covariance's orientation relative to the signal and student matters after tail activation. This demonstration leaves the joint covariance–teacher–student contractions as candidates for predicting conditional drift. Their ability to predict multi-update outcomes requires trajectory evidence. [Complete numerical results and separating rates](../results/centered_drift_mechanisms/spectral/boundaries.csv) · [Full state matrices](../results/centered_drift_mechanisms/spectral/states.json)

## Independent certificates and reproduction

For both separating pairs, degree-exact $9^5$ tensor Gaussian quadrature evaluates $F(W-\eta g)-F(W)$ directly at the stated rate. The largest discrepancy between direct quadrature and the cumulant-based computation for these four cases is below $1.5\times10^{-16}$. A separate exact-arithmetic check expands the updated risk over a rational polynomial ring and integrates each monomial using independent Gaussian moments $E[X^{2k}]=(2k-1)!!\,\operatorname{Var}(X)^k$. The head-supported witness uses rational raw weights and Gaussian coordinates with rational variances. The active witness uses rational whitened factors and standard normal coordinates. Every reduced cubic has exactly one sign change, a negative constant and a positive leading coefficient. Descartes' rule therefore certifies a unique positive root. The saved rational signs at the separating rates certify the ordering of those first roots independently of the floating-point root finder. [Exact coefficients and signs](../results/centered_drift_mechanisms/spectral/exact_signs.json) · [Certificate implementation](../scripts/verify_centered_witness_signs.py)

Run the deterministic witness into a fresh directory. The optional `--exact-signs` flag uses SymPy 1.14 in the validated environment. Omitting it generates all numerical tables, states and the plot using the standard numerical stack.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m scripts.centered_spectral_witness --output /tmp/centered-spectral-replay --exact-signs
python -m pytest -q tests/test_centered_padding.py
```
