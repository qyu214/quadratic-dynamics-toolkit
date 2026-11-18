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
| $G$ | $\|\nabla_W F\|_F^2=\dfrac{16}{m}\mathrm{tr}(M A S A)$ |
| $C_2$ | $h^2\mathbb E[q^2(\|L\|_F^2+2\langle A,K\rangle)]$ |
| $C_3$ | $-2h^3\mathbb E[q^3\langle L,K\rangle]$ |
| $C_4$ | $h^4\mathbb E[q^4\|K\|_F^2]$ |

The linear coefficient also follows from $\mathbb E[g\mid W]=\nabla_W F=(4/\sqrt m) S^{1/2}A U$. In particular $G$ measures squared *population* gradient norm and can differ from $\mathbb E\|g\|_F^2$. $C_4\geq0$. The residual-curvature contraction $\langle A,K\rangle$ in $C_2$ can be negative; the sign of the entire quadratic coefficient must be computed at the actual state.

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
