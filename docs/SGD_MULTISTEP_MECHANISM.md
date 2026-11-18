# From conditional drift to progress over a window

The local quartic predicts the mean change over one new observation at a known state. Over a block, improvement can come from sustained feature learning while the scalar bias fluctuates around a moving target. This note gives an exact recursion for that mechanism and identifies the probabilistic estimates a reliability theorem would need.

## Separate drift of the two risk components

Use $F=\|M-S\|_F^2$, $B=e^2/2$, and risk $R=F+B$. Here $e=b-\operatorname{tr}M$. The bias component therefore responds to **both** matrix and scalar updates. Define $C,K$ from the one-sample update $M'=M-\eta C+\eta^2K$ and write $a=q/\delta+\operatorname{tr}C$, $k=\operatorname{tr}K$. Then $e'=e+\eta a-\eta^2 k$. Expanding the two squared norms first gives their separate drift coefficients. Write $\mathbb E_k$ for conditional expectation over the next sample and $A=M-S$.

| Power of $\eta$ | Feature risk $F$ | Bias mismatch risk $B$ |
|---|---|---|
| 1 | $-2\mathbb E_k[\langle A,C\rangle_F]$ | $e\mathbb E_k[a]$ |
| 2 | $\mathbb E_k[\|C\|_F^2+2\langle A,K\rangle_F]$ | $\mathbb E_k[a^2/2-ek]$ |
| 3 | $-2\mathbb E_k[\langle C,K\rangle_F]$ | $-\mathbb E_k[ak]$ |
| 4 | $\mathbb E_k[\|K\|_F^2]$ | $\mathbb E_k[k^2/2]$ |

$K$ has rank at most one, so its squared Frobenius norm is $k^2$. The quartic coefficient splits two to one between the feature and bias terms. The feature coefficient of degree one also equals $-\langle\nabla_W F,\nabla_W R\rangle_F$. It can have either sign through coupling. The implementation evaluates lower orders of each component directly with the existing joint Gaussian moment engine and reuses the validated total quartic for the last term. Quadrature against actual SGD updates in two dimensions checks feature and bias increments separately. The analytic formula is exact in real arithmetic and its implementation uses float64. [Component code](../src/sgd_component_drift.py) · [Tests](../tests/test_sgd_component_drift.py) · [Total-risk coefficients](SGD_CONDITIONAL_DESCENT.md)

## A tractable frozen-weight control

Write $v=\operatorname{tr}M$, $n=\sigma_\epsilon^2/2$, $s=\eta/\delta$, $t=(1-s)^2$, and $\mathcal F_k$ for information up to the current state. At a fixed state $q=\zeta-e$, where $\mathbb E_k\zeta=0$ and $\mathbb E_k\zeta^2=2(F+n)$. With weights held fixed but the ordinary SGD bias update applied, $e'_f=(1-s)e+s\zeta$. In particular
$$
\mathbb E_k B'_f=tB+s^2(F+n).
$$
For $0<s<2$ set $\rho=s^2/(1-t)=s/(2-s)$. At frozen weights the equilibrium mean bias energy is $\rho(F+n)$. Averaging expected total risk over the **next** $H$ updates at the frozen weights gives the exact expression
$$
V_H=\big[1+(1-a_H)\rho\big]F+a_HB+(1-a_H)\rho n,
\qquad a_H=H^{-1}\sum_{j=1}^H t^j .
$$
This uses the same positive-step window as the empirical analysis. It remains meaningful at $s=1$, when $a_H=0$. For $H=64$, the endpoints of the pilot's matrix-rate range give $a_H$ about 0.023 to 0.0023 at $\delta=.05$, and about 0.126 to 0.037 at $\delta=.20$. A larger scalar step damps initial bias mismatch sooner in these cases and raises the equilibrium noise contribution. Changing $\delta$ at fixed $\eta$ changes both effects.

Fixing $s$ and $H$ makes $V_H$ an observable of the joint state even during full SGD. If $\mu_F$ and $\mu_B$ denote the two exact conditional drifts at that state, its actual one-step mean change in the coupled system is exactly
$$
\mu_{V_H}=\big[1+(1-a_H)\rho\big]\mu_F+a_H\mu_B .
$$
It can decrease while $\mu_R=\mu_F+\mu_B$ is positive. This computable sign comparison is a diagnostic. An endpoint risk difference also contains $R-V_H=(1-a_H)[B-\rho(F+n)]$. One needs to bound this correction to deduce progress of the original risk. [Window weights and stable finite-sum evaluation](../src/sgd_component_drift.py)

An explicit example already exists within the toolkit's coupled model at an invariant zero-weight state. Take $d=r=m=1$, $H_{teacher}=\Sigma=1$, zero noise, $W_0=0$, $b_0=2$ and $s=1/5$. The weight gradient vanishes at every step and $F=1$. The mean risk is exactly
$$
\mathbb E_0R_j=1+1/9+(4/5)^{2j}(2-1/9),
$$
strictly below its initial value for every $j\ge1$. Yet $b_1=(4/5)2+(1/5)(1-z^2)$ can be arbitrarily close to zero with positive probability, since $z^2$ has a positive density near nine. At every subsequent state with $B<1/9$ the **conditional** expected next risk change is positive. This solves a multi-step example with bias burn-in and temporarily positive conditional drift. Feature learning in the nonzero-weight pilot requires the coupling analysis below.

## Exact remainder when the weights move

On a joint update, $e'=e'_f-\Delta v$. Both $e'_f$ and $\Delta v$ depend on the same sample. Define
$$
u_k=\mathbb E_k[(\Delta v)^2/2-e'_f\Delta v]
    =\mu_B-[(t-1)B+s^2(F+n)] .
$$
The second equality computes $u_k$ from the checkpoint quantities without an extra Monte Carlo sample. The joint recursion is $\mathbb E_k B_{k+1}=tB_k+s^2(F_k+n)+u_k$. With $T_k=B_k-\rho(F_k+n)$ this becomes
$$
\mathbb E_k T_{k+1}=tT_k+u_k-\rho\mu_F(X_k).
$$
Thus $T$ contracts in mean conditional on a small forcing term. The sign and magnitude of $u_k$ depend on feature movement. A statewise conservative bound follows directly by Cauchy–Schwarz:
$$
|u_k|\le \tfrac12\mathbb E_k[(\Delta v)^2]
 +\sqrt{2[tB_k+s^2(F_k+n)]\,\mathbb E_k[(\Delta v)^2]} .
$$

One can also isolate the scalar learning rate at a **single coupled state**. Fix the matrix rate and write $s$ for the candidate scalar rate. The same training example gives the same matrix update and $\Delta v$ for every $s$, so
$$
\mathbb E_k B'(s)=\tfrac12\mathbb E_k(e-\Delta v)^2
  +s\,\mathbb E_k[(e-\Delta v)q]+\tfrac12 s^2(2R+\sigma_\epsilon^2).
$$
For $2R+\sigma_\epsilon^2>0$ the unconstrained one-step minimizer is $-\mathbb E_k[(e-\Delta v)q]/(2R+\sigma_\epsilon^2)$. A restriction to nonnegative scalar rates clips this value at zero. At frozen weights the minimizer reduces to $e^2/(2R+\sigma_\epsilon^2)$. A nearly centered student with unresolved feature error then favors a small scalar update even while its weights can benefit from further training. This is a statewise explanation of the bias intervention. Training with either choice changes the distribution of later states.

There is also an exact **block** identity. Start at state $X_0$ and condition on it. For $\bar R_H=H^{-1}\sum_{j=1}^H R_j$, iterating the bias recursion gives
$$
\mathbb E_0\bar R_H-V_H(X_0)
=\frac{1}{H}\sum_{j=1}^H \mathbb E_0(F_j-F_0)
 +\frac{1}{H}\sum_{j=1}^H\sum_{i=0}^{j-1} t^{j-1-i}
    \mathbb E_0[s^2(F_i-F_0)+u_i] .
$$
For example, if $|\mathbb E_0(F_i-F_0)|\le f$ over this block and $|\mathbb E_0u_i|\le u$, the absolute forecast error is at most $f+(1-a_H)(s^2 f+u)/(1-t)$. This is an implication with identified hypotheses. A sharper one-sided bound can retain the signs of the feature differences and of $u_i$. All fixed-horizon moments here exist for the finite Gaussian model in exact arithmetic, since the iterates are polynomials of finitely many Gaussian inputs and initial parameters. Their magnitudes can grow rapidly. Agreement on a handful of empirical paths gives limited information about their tails.

## A sufficient criterion that allows steps with positive expected drift

A finite-horizon statement can use a cumulative predictable drift and a maximal martingale bound. Let $\tau$ be the first exit from a prescribed region of states. For $0\le j\le N$ define
$$
D_j=\sum_{k<j}{\bf1}_{k<\tau}\mu_R(X_k),\qquad
M_j=R_{j\wedge\tau}-R_0-D_j .
$$
Then $M_j$ is a martingale, including the **full exit step**. Conditional orthogonality gives
$$
\mathbb E M_N^2=\mathbb E\sum_{k<N}{\bf1}_{k<\tau}
\operatorname{Var}(R_{k+1}-R_k\mid\mathcal F_k)=v_N .
$$
Doob's maximal inequality applied to $M_j^2$ gives
$\Pr(\max_{j\le N}|M_j|\ge h)\le v_N/h^2$ for $h>0$.
For the operational event in the earlier 256-step study, let $\bar D_l$ average the drift sums over the steps in quarter $l$, and let $L=10\max(1,R_0)$. Define the event $A_h$ by the following simultaneous inequalities:

- $\tau>N$, $D_N<-h$, and $\max_{j\le N}D_j\le L-R_0-h$.
- For $l=3,4$, $\bar D_l<-h$ and $\bar D_l-\bar D_1<-2h$.

On $A_h\cap\{\max_j|M_j|<h\}$ the trajectory stays beneath the excursion limit, has a lower endpoint than its initial risk, and meets both late-window conditions. The two-window difference can consume up to $2h$ of martingale error. Hence the joint operational probability in exact arithmetic is at least $1-\Pr(A_h^c)-v_N/h^2$. The argument allows individual positive increments of $D$. Its value hinges on quantitative control of $A_h$ and $v_N$ over **all** relevant steps. Checkpoint drift signs alone cannot bound either probability. A record of finite numerical outputs additionally depends on the arithmetic used by the solver. [Operational definition](SGD_RELIABLE_PROGRESS.md)

The exit-step convention matters for Gaussian data. Prior to exit, bounded state quantities give access to Gaussian conditional moments. The next input and the exit overshoot can still be large. A uniform bounded-increment concentration argument would require truncating or separately controlling innovations and accounting for the associated bias and tail event. Multiplying a drift estimate by the indicator of *no exit after seeing the next input* generally changes its conditional expectation. A stopped theorem controls the original process only after the exit probability has also been bounded. The unrestricted mean has an additional tail-integrability obligation. [Rare-path example](LR_THEORY.md)

## Most valuable next result

Establish a **localized block-progress inequality for the original risk** in the colored, fixed-width model. Start with a block comparable to a bias mixing time, followed by the actual 64-update windows. The deliverable would be a finite-sample upper bound on the block mean change with explicit contributions from feature learning, bias burn-in, motion of $v$, and the probability of an excursion. This targets the gap between frequent positive next-step drift and sustained progress on real paths.

1. Work on states with bounded $F,B,v$ and enough student overlap with the leading teacher modes to generate a quantitative feature drift. Small total gradient energy can follow bias equilibration; aggregate overlap and blockwise feature progress are more specific hypotheses to investigate.
2. Use the exact signed forcing $u_k-\rho\mu_F$ to bound the departure from the frozen-bias control. A geometric convolution weights recent forcing. Estimates based on signed conditional moments may be much tighter than discarding all cancellations.
3. Control martingale fluctuations in endpoint and window averages and bound the exit probability, including the final jump. A useful high-probability guarantee for typical initializations must state its initialization event and its probability.
4. Test prescribed bounds under independent data before any dimension extrapolation. A successful proof should identify where the reliable range ends for this horizon and account for feature/bias feedback at the faster rate.

The exact identities specify observables and error terms. A sufficient bound with useful numerical constants on the full coupled trajectories, and a general learning-rate law in dimension, remain open.
