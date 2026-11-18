# Conditional feature-risk drift for exact-centered online SGD

## State, loss and update

Condition on a fixed finite $W\in\mathbb R^{d\times m}$, where $m=r_s$. Let $S=\Sigma$ be the positive diagonal covariance, $H$ the existing normalized teacher, $z\sim N(0,I)$, $x=S^{1/2}z$, and $\epsilon\sim N(0,\sigma^2)$ independent of $z$. The centered teacher observation is $x^\top Hx-\mathrm{tr}(SH)+\epsilon$. Work in whitened coordinates

$$
U=S^{1/2}W/\sqrt m,\quad M=UU^\top,\quad D=S^{1/2}HS^{1/2},\quad A=M-D,\quad F(W)=\mathrm{tr}(A^2).
$$

The sample residual and its half-squared-loss gradient are

$$
q=z^\top A z-\mathrm{tr}(A)-\epsilon,\qquad
g=\frac{2}{m}q(xx^\top-S)W .
$$

We use a single fresh example, raw weight learning rate $\eta$, and no scalar parameter or weight decay. $F$ omits the irreducible noise term $\sigma^2/2$ from the expected sample loss, so their gradients agree. With $h=2/m$ and $T=S(zz^\top-I)$, the exact update $W'=W-\eta g$ gives $U'=(I-h\eta qT)U$. Define $L=TM+MT^\top$ and $K=TMT^\top$. Then

$$
A'=A-h\eta qL+h^2\eta^2 q^2K.
$$

The identity is pathwise, including for a rank-deficient teacher and for a student initially supported on a strict coordinate subset. $K$ is positive semidefinite and can have rank greater than one. The subtraction of $S W$ in the sample estimator contributes to both $L$ and $K$.

## Four coefficients

Write $\langle J,N\rangle=\mathrm{tr}(J^\top N)$. Expanding the square of $A'$ gives the following **exact** conditional expectation for every finite rate at this state.

$$
\mathbb E[F(W')-F(W)\mid W]=-\eta G+\eta^2 C_2+\eta^3 C_3+\eta^4 C_4.
$$

| Coefficient | Value |
|---|---|
| $G$ | $\lVert\nabla_W F\rVert_F^2=\dfrac{16}{m}\mathrm{tr}(M A S A)$ |
| $C_2$ | $h^2\mathbb E[q^2(\lVert L\rVert_F^2+2\langle A,K\rangle)]$ |
| $C_3$ | $-2h^3\mathbb E[q^3\langle L,K\rangle]$ |
| $C_4$ | $h^4\mathbb E[q^4\lVert K\rVert_F^2]$ |

The linear coefficient also follows from $\mathbb E[g\mid W]=\nabla_W F=(4/\sqrt m) S^{1/2}A U$. In particular $G$ measures squared *population* gradient norm and can differ from $\mathbb E\|g\|_F^2$. $C_4\geq0$. The residual-curvature contraction $\langle A,K\rangle$ in $C_2$ can be negative, so the sign of the entire quadratic coefficient must be computed at the actual state.

## Deterministic Gaussian evaluation

The following scalar contractions specify every term evaluated by the code. Define $v=Sz$, $u=Mz$, $w=SMz$, $p=z^\top Mz$, $B=SM+MS$, and $C=SMS$. Then

$$
L=vu^\top+uv^\top-B,\qquad K=pvv^\top-vw^\top-wv^\top+C .
$$

Use $ab=a^\top b$ and $aJb=a^\top Jb$ for vectors $a,b$ and symmetric $J$. Each such scalar is one Gaussian quadratic form. Ordinary products of these scalars are parenthesized below.

$$
\begin{aligned}
\|L\|_F^2 &= 2(uu)(vv)+2(uv)^2-4(uBv)+\mathrm{tr}(B^2),\\
\langle A,K\rangle &=p(vAv)-2(wAv)+\mathrm{tr}(AC),\\
\langle L,K\rangle &=2p(uv)(vv)-2(uv)(wv)-2(uw)(vv)+2(uCv)\\
 &\quad-p(vBv)+2(wBv)-\mathrm{tr}(BC),\\
\|K\|_F^2 &=p^2(vv)^2-4p(vv)(wv)+2(wv)^2+2(vv)(ww)\\
 &\quad+2p(vCv)-4(wCv)+\mathrm{tr}(C^2).
\end{aligned}
$$

For example, $vv=z^\top S^2 z$, $uv=z^\top M S z$, $vAv=z^\top S A S z$, $wAv=z^\top M S A S z$, and $wCv=z^\top M S C S z$. These enter joint moments with powers of the centered residual quadratic form $A$. Even one term such as $\mathbb E[q^2(vAv)p]$ involves the orientations of $A$, $S$ and $M$. In the diagonal covariance/teacher model the random student Gram $M$ can be nondiagonal. Collecting eigenvalue powers of $S$ alone discards these mixed products.

For a list of symmetric quadratic-form matrices $E_j$, the joint cumulants of $z^\top E_jz$ are derivatives at the origin of

$$
-\tfrac12\log\det(I-2\textstyle\sum_j t_j E_j)
=\sum_{n\ge1}\frac{2^{n-1}}{n}\,\mathrm{tr}\!\left[(\textstyle\sum_j t_j E_j)^n\right].
$$

A scalar made with an asymmetric matrix uses its symmetric part in this formula. Representing $q$ by the form $A$, subtracting $\mathrm{tr}(A)$ sets its first cumulant to zero. The independent Gaussian noise adds $\sigma^2$ to its second cumulant. Summing products of mixed cumulants over set partitions gives the required moments. The largest degree is eight in quadratic forms, i.e. sixteen in the input coordinates. Each evaluation uses dense $d\times d$ matrix products with a fixed finite collection of trace words and partitions. At fixed moment order the cost is $O(d^3+d^2m)$ arithmetic and $O(d^2+dm)$ storage. This diagnostic is for small checkpoint states. It shares the Gaussian moment recurrence and real-root routine with earlier studies. The coefficient formulas above follow from the differentiated centered predictor. [Implementation](../src/centered_drift.py) · [Moment recurrence and root isolation](../src/conditional_descent.py)

## Reading a local boundary

Let $P(\eta)$ denote the conditional drift. The reported boundary is the right endpoint of the first connected open interval $(0,\eta_*)$ on which $P(\eta)<0$. When $G>0$, divide by $\eta$ and find the first positive root of $-G+C_2\eta+C_3\eta^2+C_4\eta^3$. A tangent root still breaks strict descent. If the first nonzero coefficient of $P$ is positive, or if the quartic vanishes identically, the boundary is zero. A negative initial sign and no positive root give an infinite boundary. At $W=0$ the update is zero for every sample. At exact interpolation without observation noise, $q=0$ identically. The root routine isolates roots of the supplied float64 coefficients using rational arithmetic and returns the first representable rate at or above the root. Gaussian integrals and coefficient arithmetic are evaluated in float64.

These statements concern the drift at the conditioned state. GF in toolkit units follows $\dot W=-m\nabla F$ with $t=k\eta/m$ for ordinary SGD. Finite updates randomly change $A$ and $M$ and, with them, the next local boundary. An expectation conditioned on the initial state alone does not establish high-probability progress over a sample budget.

## A third tail moment appears after two steps

**Proposition.** Fix a head-supported initial $W_0=\begin{bmatrix}W_h\\0\end{bmatrix}$ and teacher, and fix the head covariance and independent Gaussian observation noise. Compare two positive diagonal tails $J_a,J_b$. Write $s_{k,J}=\sum_{j\in J}\lambda_j^k$, $C_0=W_h^\top S_h W_h/m$, and $\ell=W_h^\top x_h$. Subscripts $a,b$ denote expectations for the respective padded models. If $s_{2,a}=s_{2,b}$, then for **two** independent centered online updates at the same raw rate,

$$
\mathbb E_a F(W_2)-\mathbb E_b F(W_2)
=-\frac{64}{m^4}\,\mathbb E_h[q^2\|C_0\ell\|^2]\,(s_{3,a}-s_{3,b})\eta^3+O(\eta^4).
$$

Here the head expectation includes the noise in the first label. There is also a closed contraction for this multiplier. Since $U_h^\top U_h=C_0$, $\|C_0\ell\|^2=m z_h^\top M_h^3 z_h$. The Gaussian third joint cumulant and the variance of $q$ give

$$
\mathbb E_h[q^2\|C_0\ell\|^2]
=m\left[(2F+\sigma^2)\mathrm{tr}(M_h^3)+8\,\mathrm{tr}(A_h^2 M_h^3)\right].
$$

Both traces on the right are nonnegative. A nonzero student and positive residual variance suffice for a strictly positive multiplier. The remainder describes $\eta\to0$ with both models fixed. The coefficient is strictly signed if $s_3$ differs and the head expectation is positive. Matching $s_4$ as well makes the *entire* initial one-step drift polynomial identical, by the one-step injection identity. Thus agreement of its four coefficients, and of its first connected descent boundary, can coexist with different two-step expected risks for sufficiently small positive rates. [One-step injection identity](CENTERED_SGD_MATH.md#an-exact-example-of-residual-dimension-dependence)

**Proof.** Write $\bar g=\mathbb E[g\mid W_0]$ and let $D$ denote state differentiation in the following display. Condition on the first update, apply the quartic at $W_1=W_0-\eta g$, and expand at $W_0$. All coefficients below are evaluated there.

$$
\begin{aligned}
\mathbb E F(W_2)=F(W_0)-2\eta G
 &+\eta^2\big(2C_2+DG[\bar g]\big)\\
 &+\eta^3\big(2C_3-DC_2[\bar g]-\tfrac12\mathbb E D^2G[g,g]\big)+O(\eta^4).
\end{aligned}
$$

For each pair of examples $W_2$ is a polynomial of degree at most four in $\eta$, so $F(W_2)$ has degree at most sixteen. Its coefficients have finite Gaussian moments. This justifies termwise expectations. Both $G$ restricted to the head and the head-supported $\bar g$ agree. For *every* head state, the one-step injection formula expresses the extra drift as a term proportional to $s_2$ starting at order two, plus a term proportional to $s_2^2+2s_4$ starting at order four. Thus $C_2$, $C_3$ and the head derivative $DC_2[\bar g]$ also agree when $s_2$ matches.

To evaluate the only remaining term, write the population gradient as $(4/m) S P$, where $P=W C(W)-H S W$ and $C(W)=W^\top S W/m$. At the starting state each tail gradient row is $g_j=h q\sqrt{\lambda_j}\,z_j\ell^\top$, $h=2/m$. Expand $G(W_0+v g)$ to second order in a scalar $v$. The extra quadratic coefficient relative to the same head example with the tail omitted is

$$
\frac{16}{m^2}\left(
2\langle S_hP_h,S_hW_h C_{2,t}\rangle
+\sum_{j\in J}\lambda_j^2\|g_j C_0\|^2\right),
\qquad C_{2,t}=m^{-1}\sum_{j\in J}\lambda_j g_j^\top g_j .
$$

Indeed $C_{2,t}$ first enters the head gradient at order $v^2$, while the leading tail gradient is proportional to $v\lambda_j g_j C_0$. Conditional on the head, $\mathbb E C_{2,t}=h^2 q^2s_2\,\ell\ell^\top/m$. Therefore the first term cancels between the two models. The second has conditional expectation $h^2 q^2s_3\|C_0\ell\|^2$ inside the parentheses. Its negative enters the two-step cubic coefficient, which proves the formula.

**Independent two-sample check.** Use a unit-variance one-dimensional head, unit teacher, and three tail rows. The two tails are $\sqrt{(0.01,0.73,0.73)}$ and $\sqrt{(0.25,0.25,0.97)}$ componentwise. They have $s_2=1.47$, $s_4=1.0659$, and $s_3=1.24842455$ and $1.20533921$, respectively. Initialize the single active weight at $0.6\sqrt m$. Expanding two actual sample updates in $\eta$ and integrating their cubic coefficients by tensor Gaussian quadrature yields the following values. Seven head nodes and three nodes per tail coordinate per draw integrate every required monomial.

| Width | Common initial descent boundary | Two-step cubic, first tail | Two-step cubic, second tail | Cubic difference |
|---:|---:|---:|---:|---:|
| 1 | 0.01257632 | 16306.990339 | 16307.517298 | −0.52695915 |
| 3 | 0.03772897 | 603.962605 | 603.982122 | −0.01951701 |

For the pilot's two-dimensional head, the same formula gives a cubic difference of −0.01417305 for these tails. The one-dimensional proposition check predicts the tabulated differences using $\mathbb E[(z^2-1)^2z^2]=10$ for the common head. Their magnitudes are small compared with the shared part of the cubic coefficient. A sign comparison at a specified finite rate requires control of the higher powers. A long-horizon reliability claim also requires information about the random states reached later. [Two-step regression test](../tests/test_centered_drift_two_step.py)

### A finite-rate two-step witness

For width one take **half the common initial boundary**, $\eta=0.006288161703064507$. Both spectra start at $F_0=0.4096$ and have $\mathbb E F_1=0.3979082173$. Direct two-sample Gaussian integration gives $\mathbb E_a F_2=10.17911856$ and $\mathbb E_b F_2=10.20184323$. The paired difference is $-0.02272466753$. This is an unconditional finite-horizon mean. It can give substantial weight to rare samples. The small-rate cubic alone predicts a difference of about $-1.31\times10^{-7}$ at this rate, which shows the importance of higher terms even inside the initial one-step descent interval.

The calculation integrates the two sample-update formulas directly in float64. As a polynomial in the *first* example, $W_1$ has coordinate degrees at most four in the head and one in each tail. $W_2$ is cubic in $W_1$ at fixed rate, and $F$ is quartic in $W_2$. The resulting first-draw degree bounds are 48 and 12. In any coordinate of the fresh example the bound is 16. A tensor Gaussian rule with orders $(25,7,9)$ for first head, first tail and fresh coordinates integrates polynomials of those degrees in exact arithmetic. Coordinate signs in the first example can be folded because reflecting both examples by the same diagonal sign matrix preserves the Gaussian law. The one active initial weight can change sign under that reflection, which only introduces a global student sign and leaves every squared prediction and risk invariant. An independent higher-order rule $(27,9,11)$ from SciPy changed each reported mean by less than $2\times10^{-13}$ and the paired difference by less than $2\times10^{-15}$. This comparison checks floating-point sensitivity. [Numerical witness](../results/centered_drift_mechanisms/two_step_witness.json) · [Reproduction script](../scripts/centered_two_step_witness.py)

Run `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m scripts.centered_two_step_witness` to print both sets of measurements.
