# A spectrum-dependent sufficient rate at a fixed state

For online SGD in the toolkit's matrix-rate units, a sufficient rate for **one-step conditional expected descent** can depend on $s_2=\operatorname{tr}(\Sigma^2)$ instead of the ambient dimension. Below is a uniform statement on a specified set of states. It complements the much sharper numerical calculation of the expected risk polynomial at an individual state. [Exact coefficient derivation](SGD_CONDITIONAL_DESCENT.md)

**Claim.** Consider centered Gaussian inputs with the model and gradient normalization in Section 3.1. Write $m$ for the student width. Fix the bias scale $\delta>0$, and upper bounds on the noise standard deviation, $\operatorname{tr}M$, and population risk $R$. Suppose the current state's gradient energy $G=\|\nabla_W R\|_F^2+(\partial_b R)^2/\delta$ exceeds a constant $g>0$. There is a constant $c>0$ depending only on those fixed quantities such that
$$
0<\eta\le c/(1+s_2)
\quad\Longrightarrow\quad
\mathbb{E}[R_{k+1}-R_k\mid W_k,b_k]\le-\eta G/4 .
$$
This is a conditional claim at any state meeting the bounds. In particular, $c$ can shrink as the gradient energy approaches zero.

A counterexample explains the gradient-energy condition. In the noiseless normalized teacher model, take $W=0$ and $b=0$. The mean gradient vanishes. One sample leaves the weights at zero but gives $b'=-\eta y/\delta$. Since $\operatorname{Var}(y)=2$, the expected risk **increases** by $\eta^2/\delta^2$ at every positive rate. [Numerical check](../tests/test_spectral_certificate.py)

## A computable certificate

Let $z\sim N(0,I)$, $x=\Sigma^{1/2}z$, $U=\Sigma^{1/2}W/\sqrt m$, $M=UU^\top$, $S=\Sigma^{1/2}H\Sigma^{1/2}$, $A=M-S$, and $e=b-\operatorname{tr}M$. Here $H$ is the normalized teacher. With independent centered Gaussian noise $\epsilon$ the residual is $q=z^\top A z-\operatorname{tr}A-e-\epsilon$. Then $R=\|A\|_F^2+e^2/2$. One sample gives $U'=U-\eta P$ and $b'=b+\eta q/\delta$, where
$$
P=\frac{2q}{m}(\Sigma z)(U^\top z)^\top .
$$
The second covariance factor enters here because the gradient uses $x$ and the risk weights the student by $\Sigma^{1/2}$. In the product space with the Frobenius/Euclidean norm set $V=(A,e/\sqrt2)$, $L=UP^\top+PU^\top$, $K=PP^\top$,
$$
D=(-L,(q/\delta+\operatorname{tr}L)/\sqrt2),\qquad
J=(K,-\operatorname{tr}K/\sqrt2).
$$
The post-update risk is exactly $\|V+\eta D+\eta^2 J\|^2$. Its expected linear coefficient is $-G$ because the sample gradients are unbiased. If $d_2\ge(\mathbb E\|D\|^2)^{1/2}$ and $j_2\ge(\mathbb E\|J\|^2)^{1/2}$, Cauchy–Schwarz bounds the higher-order contribution by
$$
C_2\eta^2+C_3\eta^3+C_4\eta^4,\qquad
C_2=d_2^2+2\sqrt R j_2,\quad C_3=2d_2 j_2,\quad C_4=j_2^2.
$$
For $G>0$, take the minimum of $(G/(4 C_i))^{1/(i-1)}$ over positive $C_i$, $i=2,3,4$. Each remainder term is then at most $\eta G/4$, proving the stated descent margin. The bound deliberately makes no use of cancellation among coefficients.

Here are explicit moment bounds used by the pilot. Denote scalar or norm-valued conditional $L^p$ norms by $\|\cdot\|_p$. Write $a_p=(\mathbb E|g_0|^p)^{1/p}$ and $a_*=(\mathbb E|g_0^2-1|^{12})^{1/12}$ for $g_0\sim N(0,1)$, and $v=\operatorname{tr}M$. For the centered form $X=z^\top A z-\operatorname{tr}A$, the Gaussian log moment generating function gives $\kappa_1(X)=0$ and $\kappa_j(X)=2^{j-1}(j-1)!\operatorname{tr}(A^j)$ for $j\ge2$. Since $|\operatorname{tr}(A^j)|\le\|A\|_F^j$, the absolute value of each set-partition term of $\mathbb E X^{12}$ is bounded by the corresponding nonnegative term for $g_0^2-1$ times $\|A\|_F^{12}$. Hence $\|X\|_{12}\le a_*\|A\|_F$ independently of rank. The triangle inequality gives
$$
\|q\|_{12}\le Q=a_*\|A\|_F+|e|+a_{12}\sigma_\epsilon .
$$
For a Gaussian vector $Y$, $\|\|Y\|_2\|_{12}\le a_{12}\sqrt{\operatorname{tr}\operatorname{Cov}Y}$ when its mean is zero. This follows by applying the $L^6$ triangle inequality to the sum of its squared coordinates. Hölder with three factors bounds the conditional $L^4$ norm of $\|P\|_F$ by
$$
p_4=\frac{2}{m}Q\,a_{12}^2\sqrt{s_2v}.
$$
This inequality allows dependence among all three factors. The exact residual second moment is $2R+\sigma_\epsilon^2$. Since $\|L\|_F$ and $|\operatorname{tr}L|$ are both at most $2\sqrt v\|P\|_F$, and $P$ has rank at most one, we can use
$$
d_2=(2+\sqrt2)\sqrt v\,p_4+\frac{\sqrt{2R+\sigma_\epsilon^2}}{\sqrt2\delta},\qquad
j_2=\sqrt{3/2}\,p_4^2 .
$$
This gives an explicit finite-dimensional certificate from the same state used for the conditional polynomial. It also explains its conservatism, particularly for small $G$. [Certificate implementation](../scripts/conditional_rate_pilot.py)

## What the dimension dependence buys

Under the claim's bounds, $p_4=O(\sqrt{s_2})$, $C_2=O(1+s_2)$, $C_3=O((1+s_2)^{3/2})$, and $C_4=O((1+s_2)^2)$, with constants independent of $d$. The moment estimates use $2/m\le2$ and introduce no additional width or rank factor. The lower bound on $G$ can itself deteriorate when width increases or as the bias equilibrates. Substitution of $\eta=c/(1+s_2)$ for sufficiently small $c$ proves the claim. For $\sigma_i=i^{-\beta}$ the denominator grows as $d$ at $\beta=0$, as $d^{1-2\beta}$ for $0<\beta<1/2$, logarithmically at $\beta=1/2$, and stays bounded at $\beta>1/2$. The result applies to nonzero, nonstationary weight states. For example, keeping the first $r$ teacher modes and a nonzero student supported on those modes fixed, with $|e|$ bounded away from zero, supplies such a family as $d$ increases.

The HiLD paper's Theorem 1 uses a small step of order $o(1/d)$, growing widths and a shrinking bias timescale in a result about learning curves over many updates. The claim above controls a single step with a fixed bias scale and a lower bound on gradient energy. Extending it to that theorem's setting would require tracking the width and bias constants, the probability of leaving the bounded region, the gradient energy during learning, and the risk contribution from excursions. With Gaussian inputs a nonzero step can encounter arbitrarily large samples. A finite-horizon empirical progress probability provides a separate measurement. [HiLD manuscript, Theorem 1 and Remark 2](https://openreview.net/pdf?id=Up11AQvPhV) · [Finite-horizon study](SGD_RELIABLE_PROGRESS.md)
