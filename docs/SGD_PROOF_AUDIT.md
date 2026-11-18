# Independent audit of the one-step SGD descent bound

**Verdict.** At the fixed pre-update state and for the Gaussian online algorithm specified in the toolkit, the four coefficients of conditional expected risk change and the spectral sufficient-rate inequality are correct. The certificate can be tens of times smaller than the first positive root even at an ordinary initialization. Its weakest hypothesis for a trajectory argument is a uniform positive lower bound on gradient energy. Rank-constrained optima can have zero population gradient and positive sample-gradient variance. [Audited spectral statement](SGD_SPECTRAL_DESCENT.md) · [Audited coefficient derivation](SGD_CONDITIONAL_DESCENT.md)

## Audit through an independent test observation

Fix $(W,b)$, student width $m$, and a training draw $(x,y)$ with residual $q=\|W^\top x\|^2/m-b-y$. Draw an independent, noise-free test example $(x',y')$ from the same population and denote its pre-update residual by $q'$. The noise-free test half-loss has expectation $R$. Set $t=W^\top x$, $t'=W^\top x'$, $k=x^\top x'$. The manuscript's raw matrix update gives $t'_{\rm new}=t'-(2\eta/m)qkt$, and its bias update gives $b_{\rm new}=b+\eta q/\delta$. Therefore the new test residual is $q'+\eta a+\eta^2u$, where
$$
a=-q/\delta-(4q/m^2)k\langle t',t\rangle,\qquad
u=(4q^2/m^3)k^2\|t\|^2 .
$$
Averaging the half-squared test residual difference over **both independent draws** gives the four coefficients as
$$
\left(\mathbb E[q'a],\
\mathbb E[q'u+a^2/2],\
\mathbb E[au],\
\mathbb E[u^2/2]\right).
$$
The first entry factors through the population gradient, giving $-G=-\|\nabla_W R\|_F^2-e^2/\delta$, where $e=b-\operatorname{tr}M$. The fresh test observation integrates out prediction risk, while the training observation, including any training noise, still randomizes the update. This also fixes the signs of all bias terms. The comparison uses the public Section 3.1 convention. [HiLD manuscript](https://openreview.net/pdf?id=Up11AQvPhV)

For a second coefficient check, set $U=\Sigma^{1/2}W/\sqrt m$, $M=UU^\top$, $S=\Sigma^{1/2}H\Sigma^{1/2}$, $A=M-S$, and $h=2/m$. Write $s=\Sigma z$, $v_z=Mz$ for $x=\Sigma^{1/2}z$, and denote $p=z^\top Mz$, $a_z=s^\top s$, $j=v_z^\top v_z$, $l=s^\top v_z$, $w=s^\top A s$. Then $M'=M-\eta C+\eta^2K$, where $C=hq(sv_z^\top+v_zs^\top)$ and $K=h^2q^2p\,ss^\top$. Expanding $R=\|A\|_F^2+e^2/2$ gives the following contributions before taking expectations.

| Order | Feature risk | Bias risk |
|---|---|---|
| $\eta$ | $-2\langle A,C\rangle$ | $e(q/\delta+2hql)$ |
| $\eta^2$ | $h^2q^2(2a_z j+2l^2+2pw)$ | $q^2[(1/\delta+2hl)^2/2-eh^2pa_z]$ |
| $\eta^3$ | $-4h^3q^3pa_zl$ | $-h^2q^3pa_z(1/\delta+2hl)$ |
| $\eta^4$ | $h^4q^4p^2a_z^2$ | $h^4q^4p^2a_z^2/2$ |

The row sums recover the stored $c_1,\ldots,c_4$. The Gaussian log moment-generating function for these quadratic forms uses $-\tfrac12\log\det(I-2L)$ near $L=0$. Centering the residual changes its first cumulant, and independent Gaussian noise adds its variance to the second. The multinomial matrix-power recurrence accounts for distinct orderings of noncommuting factors and multiplies the trace by the factorial of each multiplicity on differentiation. The highest joint cumulant order required is eight. [Moment implementation](../src/conditional_descent.py)

The diagnostic's rational root isolation operates on the stored binary coefficients. It returns the first representable float at or above the strict-descent endpoint. For an ordinary nonstationary state $c_1<0$. A tangent positive zero already interrupts strict descent. When $G=0$ the next coefficients determine the sign. Near cancellation a real-arithmetic proof supplies no floating-point guarantee on the coefficients' signs. The numerical tests use independent Gaussian quadrature at finite states and do not provide interval arithmetic near a multiple root.

## Explicit constants and dependence

Use $\bar R,\bar v,\bar\sigma$ as upper bounds on $R$, $v=\operatorname{tr}M$, and observation-noise standard deviation, respectively. Assume $G\ge g>0$ and fix $\delta>0$. Put $s_2=\operatorname{tr}\Sigma^2$, $a_{12}=(11!!)^{1/12}=2.1614011$, and $a_*=(\mathbb E|Z^2-1|^{12})^{1/12}=8.6990240$ for standard normal $Z$. Define
$$
\begin{aligned}
Q &= (a_*+\sqrt2)\sqrt{\bar R}+a_{12}\bar\sigma,\\
P &= (2/m)Q\,a_{12}^2\sqrt{\bar v},\\
D_1 &= (2+\sqrt2)\sqrt{\bar v}\,P,\qquad
D_0=\sqrt{2\bar R+\bar\sigma^2}/(\sqrt2\,\delta),\\
H_D&=\sqrt{D_1^2+D_0^2},\qquad J=\sqrt{3/2}\,P^2,\\
K_2&=H_D^2+2\sqrt{\bar R}\,J,\qquad K_3=2H_DJ,\qquad K_4=J^2 .
\end{aligned}
$$
These constants can be checked step by step:

1. Centered Gaussian quadratic cumulants are $2^{j-1}(j-1)!\operatorname{tr}(A^j)$ for $j\ge2$. Bounding $|\operatorname{tr}(A^j)|$ by $\|A\|_F^j$ and summing the positive majorants for the twelfth moment gives $\|z^\top Az-\operatorname{tr}A\|_{12}\le a_*\|A\|_F$. This remains valid for indefinite $A$. Also $|e|\le\sqrt{2R}$ and $\|A\|_F\le\sqrt R$. Hence $\|q\|_{12}\le Q$.
2. The whitened update direction is $(2/m)q(\Sigma z)(U^\top z)^\top$. Hölder with three factors in $L^{12}$ bounds the $L^4$ norm of its Frobenius norm by $P\sqrt{s_2}$. For each of the two Gaussian vectors $Y$, the inequality $\|\|Y\|_2\|_{12}\le a_{12}\sqrt{\mathbb E\|Y\|^2}$ follows by applying the $L^6$ triangle inequality to the sum of squared coordinates. The three factors may be dependent.
3. In the lifted risk norm on $(A,e/\sqrt2)$, the $L^2$ norms of the order-one and order-two perturbations are bounded by $D_1\sqrt{s_2}+D_0$ and $Js_2$ respectively. The factor $2+\sqrt2$ bounds the matrix plus trace terms of $UP^\top_{\rm draw}+P_{\rm draw}U^\top$. Rank at most one gives $\|P_{\rm draw}P_{\rm draw}^\top\|_F=\operatorname{tr}(P_{\rm draw}P_{\rm draw}^\top)$, yielding $\sqrt{3/2}$ for the lifted quadratic term. The bias term uses the exact identity $\mathbb E q^2=2R+\sigma_\epsilon^2$. Cauchy–Schwarz gives $D_1\sqrt{s_2}+D_0\le H_D\sqrt{1+s_2}$.
4. The higher-order contributions to the drift are bounded above by $K_2(1+s_2)\eta^2+K_3(1+s_2)^{3/2}\eta^3+K_4(1+s_2)^2\eta^4$. Set
$$
c=\min_{i=2,3,4:K_i>0}\{(g/(4K_i))^{1/(i-1)}\}.
$$
For $0<\eta\le c/(1+s_2)$, each term is at most $\eta g/4$. Subtracting $\eta G$ gives the claimed $-\eta G/4$ bound.

Dimension enters explicitly through $s_2$. For the toolkit spectrum it is $\sum_{i=1}^d i^{-2\beta}$. Width enters $P$ via $2/m$ and also affects the typical $v,R,G$. The constants can be made uniform over widths by using $2/m\le2$ **if the same state bounds hold**. Column replication is a useful units check. Repeating each student column $k$ times leaves $M,R,e$ fixed. Taking $(m,\eta,\delta)$ to $(km,k\eta,k\delta)$ preserves both sample updates after replication. Consequently $c_j$ scales by $k^{-j}$, $G$ scales by $k^{-1}$ and the pointwise sufficient and exact boundaries scale by $k$. The scalar response enters via $D_0\propto1/\delta$ and $G=\|\nabla_W R\|^2+e^2/\delta$. The certificate can deteriorate when the bias is made faster even if its gradient contribution grows.

## Initialization and a quantitative check

With independent $W_{ij}\sim N(0,\tau^2)$, $v_0$ is distributed as $(\tau^2/m)\sum_i\sigma_i\chi^2_{m,i}$ with independent chi-squares. Thus
$$
\mathbb E v_0=\tau^2\operatorname{tr}\Sigma,\qquad
\operatorname{Var}(v_0)=2\tau^4 s_2/m.
$$
The paper uses $\tau^2=1/d$. The toolkit's teacher satisfies $\|S\|_F=1$ by its rank-truncated normalization. Since $M$ is positive semidefinite, $R_0\le(1+v_0)^2+(|b_0|+v_0)^2/2$. If $b_0$ is independent standard normal, then, conditional on $W_0$, $e_0=b_0-v_0$ has density bounded by $1/\sqrt{2\pi}$. Therefore $\Pr(G_0<g)\le \sqrt{2\delta g/\pi}$. For $V>\mathbb E v_0$ and $B>0$, the sufficient bound applies at initialization with $\bar v=V$, $\bar R=(1+V)^2+(V+B)^2/2$ and probability at least
$$
1-\frac{\operatorname{Var}(v_0)}{(V-\mathbb E v_0)^2}
 -2\Phi(-B)-\sqrt{2\delta g/\pi}.
$$
This uses Chebyshev and a union bound. The centered-bias small-ball bound uses the independent normal bias law. Deterministically balanced bias has different behavior. Initialization controls no future $G_k$ or $v_k$ without a propagation argument.

For $d=32,\ \beta=.6,\ r=8,\ m=4,\ \delta=.05$, the standard noiseless model gives $\operatorname{tr}\Sigma=8.1096433$, $s_2=3.0993461$, $\mathbb E v_0=.2534264$ and $\operatorname{sd}(v_0)=.0389018$. Taking $V=\mathbb E v_0+7\operatorname{sd}(v_0)$, $B=3$ and $g=.001$ gives probability at least .97125, $\bar R=8.5433$, $c=6.808\times10^{-9}$ and a uniform initial-state rate of $1.661\times10^{-9}$. This construction deliberately pays for a small possible slope and the tails of initialization.

For a pointwise comparison, take replicate 0 at the same model parameters with the existing initialization root 49101. The actual state has $v=.2765402$, $e=.9939932$, $R=1.4085192$, $\|\nabla_W R\|_F^2=.2723175$ and $G=20.0327653$. Substitution of the **state's** $\|A\|_F,|e|$ in the pointwise bounds gives $\|q\|_{12}\le9.31286$, $p_4=20.1390$, $d_2=59.8945$, $j_2=496.732$. The three rate limits are .00105073, .00917426 and .0272780. The first binds. The exact drift coefficients are $(-20.0327653,571.089371,195.188492,239.279255)$ with first positive boundary .0346504. Both the pointwise certificate and the exact boundary are present in the previously published data. [Stored states](../results/conditional_rate_pilot/states.csv) · [Pointwise certificate](../scripts/conditional_rate_pilot.py)

## Where the proof stops

At any constrained global minimizer with $m<r$ a nonzero stochastic gradient can perturb an already optimal student. For a teacher with eigengap $S_m>S_{m+1}>0$, take $M$ to be its top-$m$ truncation and $b=\operatorname{tr}M$. Then $G=0$. The unresolved teacher modes give $q\ne0$ almost surely, and a fresh Gaussian draw introduces weight components in the omitted directions almost surely. The weighted Gram matrix changes from the unique best rank-$m$ matrix. Exact population risk consequently increases in expectation for every positive step. A gradient floor throughout optimization would exclude just such a state. With an exactly realizable noiseless teacher, an interpolating student instead has zero sample gradients and constant risk.

The algebra and the conditional bound are proved for one Gaussian update. The explicit $c$, the startup probability estimate and the column-replication check follow from those assumptions. The strongest evidence for a pathwise rate is still the defined finite-horizon experiment. Moving from one to many updates requires controlling when the path exits bounded regions, the variation in $G$, and the accumulated stochastic residual. Applying the previous inequality only to observed steps with a favorable slope omits the contribution of the other steps and of failures. The paper's Theorem 1 has other width and bias-timescale hypotheses and concerns a learning curve. This audit supplies no strengthening of that theorem. [HiLD manuscript, Theorem 1](https://openreview.net/pdf?id=Up11AQvPhV)

Run the independent audit with the command below. Tests integrate independent training and test observations directly in prediction space, check the width/bias scaling, and exercise an optimum with persistent sample noise. The original suite separately checks the matrix expansion against actual SGD updates. [Independent tests](../tests/test_sgd_proof_audit.py) · [Original checks](../tests/test_conditional_descent.py)

```bash
python -m pytest -q tests/test_sgd_proof_audit.py tests/test_conditional_descent.py tests/test_spectral_certificate.py
```
