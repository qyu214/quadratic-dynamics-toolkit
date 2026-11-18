# Conditional one-step descent for online quadratic SGD

Given a fixed student state $(W,b)$, the expectation over **one fresh training example** has an exact polynomial in the matrix rate $\eta$. Its first positive zero can be computed without estimating a rare fourth power from Monte Carlo samples. Each coefficient depends on the state. Conditioning on another state can therefore change the entire descent interval.

## State and rate units

We use the online SGD update in Section 3.1 of Yu, Vural, Tong and Erdogdu. The scalar bias rate is $\eta/\delta$. The loss is half squared prediction error, the matrix step uses the raw sample gradient, and the update uses the pre-step values of both parameters. The pilot sets $\delta=0.05$ and observation noise to zero. The diagnostic also allows independent Gaussian observation noise of standard deviation $\sigma_\epsilon$. Rate conversions for the manuscript appendix and toolkit GF are given in the [preceding research note](LR_THEORY.md). [HiLD manuscript](https://openreview.net/pdf?id=Up11AQvPhV)

Write $m=r_s$, $U=\Sigma^{1/2}W/\sqrt{m}$, $M=UU^\top$, $S=\Sigma^{1/2}H\Sigma^{1/2}$ for the normalized teacher, $A=M-S$, and $e=b-\operatorname{tr}M$. For $z\sim N(0,I)$, $x=\Sigma^{1/2}z$ and independent $\epsilon\sim N(0,\sigma_\epsilon^2)$, the residual is

$$
q=f(x)-y=z^\top A z-\operatorname{tr}A-e-\epsilon .
$$

The exact noise-free population risk is $R=\|A\|_F^2+e^2/2$. The noisy expected half-loss differs by the constant $\sigma_\epsilon^2/2$, so its change and that of the gap above the fixed rank floor are identical to the change in $R$.

The sample gradients are $g=(2/m)q\,xx^\top W$ and $u=-q$. Centered Gaussian quadratic-form moments give

$$
\begin{aligned}
\mathbb E[g] &= (2/m)\Sigma^{1/2}(2A-eI)\Sigma^{1/2}W,&
\mathbb E[u] &= e,\\
\mathbb E[u^2] &= 2\|A\|_F^2+e^2+\sigma_\epsilon^2,&
\mathbb E[q^2zz^\top] &= (2\|A\|_F^2+e^2+\sigma_\epsilon^2)I+8A^2-4eA .
\end{aligned}
$$

All expectations below condition on $(W,b)$. The gradient covariance contributes to expected next-step risk even when the current population gradient is small.

## Exact four coefficients

Let $h=2/m$, $s=\Sigma z$, $v=Mz$, and introduce scalar quadratic forms
$p=z^\top Mz$, $a=s^\top s$, $j=v^\top v$, $l=s^\top v$, $w=s^\top A s$.
The update of the weighted Gram matrix satisfies
$M'=M-\eta C+\eta^2 K$, with

$$
C=hq(sv^\top+vs^\top),\qquad
K=h^2q^2 p\,ss^\top,\qquad
e'=e+\eta(q/\delta+\operatorname{tr}C)-\eta^2\operatorname{tr}K .
$$

Substitution in $\|M'-S\|_F^2+(e')^2/2$ gives $F(\eta)=\mathbb E[R'-R]=\sum_{i=1}^4 c_i\eta^i$, with

$$
\begin{aligned}
c_1 &= -\|\mathbb E[g]\|_F^2-e^2/\delta,\\
c_2 &= \mathbb E\!\left[q^2\left(h^2(2aj+4l^2+2pw-epa)+
                  2hl/\delta+1/(2\delta^2)\right)\right],\\
c_3 &= -6h^3\mathbb E[q^3pal]-(h^2/\delta)\mathbb E[q^3pa],\\
c_4 &= (3/2)h^4\mathbb E[q^4p^2a^2].
\end{aligned}
$$

For example $\|C\|_F^2=2h^2q^2(aj+l^2)$ and the squared bias mismatch contributes another $2h^2q^2l^2$ to the quadratic coefficient. The latter term and the cross terms involving $1/\delta$ are needed when the bias is trained.

To evaluate the contractions, represent each scalar form by a symmetric matrix $Q_i$. For $l$ this is $(\Sigma M+M\Sigma)/2$. The log moment-generating function near zero for uncentered forms is

$$
-\tfrac12\log\det(I-2L)
=\sum_{k\ge1}\frac{2^{k-1}}{k}\operatorname{tr}(L^k),
\qquad L=\sum_i t_i Q_i .
$$

For $q$, insert $Q_q=A$ and add $-(\operatorname{tr}A+e)t_q+\sigma_\epsilon^2 t_q^2/2$ to the log generating function. Thus its first cumulant is $-e$ and its second cumulant includes independent noise variance. Extract each requested joint cumulant by differentiating the series at zero. The implementation sums the ordered matrix products by a recurrence over multiplicities, then forms joint moments from set partitions. The maximum total order is eight, from $q^4p^2a^2$. The algorithm costs $O(d^3)$ arithmetic and $O(d^2)$ storage for these fixed moment orders with dense matrices. It is a small-state diagnostic. The existing low-rank GF solver and optimizer do not need these computations. [Coefficient implementation](../src/conditional_descent.py)

## Two conditional boundaries

For a nonstationary state $c_1<0$, hence $F(\eta)<0$ for sufficiently small positive rates. Define the **connected descent boundary** as the end of the open strict-descent interval starting at zero. It is the smallest positive zero of $F(\eta)/\eta$, with infinity if the polynomial stays negative. An isolated tangent zero also ends an interval of strict negativity. When the first coefficient vanishes, factor out additional powers of $\eta$ and inspect the sign of the next coefficient. An identically zero change or an initially positive change gives a strict-descent boundary of zero.

A computable **sufficient** interval follows by retaining the leading negative coefficient and replacing each later negative coefficient by zero. The resulting polynomial bounds $F$ from above on positive rates. Its first positive root guarantees strict descent for every positive rate below that endpoint. Recorded bounds use float64 contractions. To avoid misclassifying a nearly repeated root using a complex-root tolerance, the implementation counts real roots with exact rational Sturm arithmetic on the supplied binary coefficients and returns the first representable float at or above the exact root. Real rates below the mathematical root have strict descent. On the float64 grid it suffices to test rates strictly below the reported endpoint. Conditioning of the moments themselves still matters near exact cancellation.

For example, at $W=0$ the bias is the only active update. Here $F(\eta)=-b^2\eta/\delta+(b^2+2\|S\|_F^2+\sigma_\epsilon^2)\eta^2/(2\delta^2)$. The descent boundary can be arbitrarily small as $b\to0$ even with $d,m,\delta$ fixed. At an exactly interpolating state with zero observation noise, the gradients vanish sample by sample and strict progress is impossible. Conversely, an individual stochastic step may raise risk even at a rate with negative conditional expectation.

## Dimension and proof scope

In the contractions, $a=z^\top\Sigma^2z$ has expectation $\operatorname{tr}(\Sigma^2)$. At fixed state, the other forms retain information about how the residual and student align with the covariance. In particular $\|(\Sigma M+M\Sigma)/2\|_*\le\|\Sigma\|_{op}\operatorname{tr}M$, where the star denotes the nuclear norm. Bounding every Gaussian input by its unweighted ambient norm discards this structure. The [localized sufficient-rate derivation](SGD_SPECTRAL_DESCENT.md) states when this gives a better dependence on dimension for **one fresh update**. A progression result over a fixed sample budget would additionally need to control the probability that the trajectory leaves this region or enters a state with negligible descent slope.

The HiLD theorem addresses asymptotic dynamics with growing widths, $\eta=o(1/d)$ and $\delta=o(1/\log d)$. A conditional drift calculation at selected states and fixed $\delta$ cannot change that theorem's assumptions for its full trajectory conclusion. The empirical study separately tests reliable finite-budget progress and terminal risk at the same sample count. [HiLD manuscript, Theorem 1 and Remark 2](https://openreview.net/pdf?id=Up11AQvPhV)

## Verification

Run `python -m pytest -q tests/test_conditional_descent.py`. For two-dimensional anisotropic inputs, nine Gaussian nodes per coordinate integrate polynomials through degree 17 in each coordinate. Three independent noise nodes integrate through degree five. This suffices for all four coefficients, whose highest per-coordinate degrees are 16 and four respectively. The tests compare the moment engine with an independent full-matrix expansion and compare predicted next risk with quadrature applied directly to the validated SGD update and risk evaluator. They cover a rank-deficient noiseless teacher, a full-rank noisy teacher, an exactly solvable zero-weight state, repeated positive roots and disjoint strict-descent intervals. [Numerical tests](../tests/test_conditional_descent.py)
