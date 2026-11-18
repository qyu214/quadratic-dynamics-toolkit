# Choosing a constant learning rate for finite-budget quadratic SGD

At a fixed budget of fresh examples, increasing the rate gives the student more time to learn and can amplify stochastic fluctuations. The research target is the terminal **exact population risk** at that budget. A bound ensuring approximation of a differential equation and a measured onset of instability answer different questions. The [bounded pilot](LR_PILOT.md) reports these measurements separately.

## Which SGD convention?

The source for this comparison is Yu, Vural, Tong and Erdogdu, *Feature Learning in High-Dimensions under Structured Covariance*, HiLD 2026. We use the online algorithm as printed in Section 3.1. With student width $m=r_s$, teacher matrix $H$, fresh $x\sim N(0,\Sigma)$ and independent centered observation noise $\epsilon$, write

$$
y=x^\top Hx-\operatorname{tr}(\Sigma H)+\epsilon,\qquad
f=x^\top WW^\top x/m-b,\qquad q=f-y.
$$

The loss is $q^2/2$. Its gradients at the same pre-update state are $g=(2/m)q\,xx^\top W$ and $u=-q$. For a batch of size $B$, use their arithmetic means $\bar g,\bar u$. The baseline is ordinary online SGD with $B=1$, independent $W_{0,ij}\sim N(0,1/d)$ and $b_0\sim N(0,1)$. Bias remains trainable. The noiseless pilot sets $\epsilon=0$. [HiLD manuscript, Sections 2–3.1](https://openreview.net/pdf?id=Up11AQvPhV)

| Named convention | Multiplier on $\bar g$ in the weight descent step | Multiplier on $\bar u$ in the bias descent step |
|---|---:|---:|
| Section 3.1 and pilot, parameters $\eta,\delta$ | $\eta$ | $\eta/\delta$ |
| Appendix (B.2)–(B.3), parameters $a,\delta_A$ | $ma/4$ | $a/(4\delta_A)$ |
| Original toolkit SGD, GF step $h$ and timescale $\delta_{GF}$ | $mh$ | $h/\delta_{GF}$ |

In particular, an Explorer entry with `algorithm="sgd"`, `lr=η`, `bias_rule="sgd"`, `bias_lr=η/δ` and zero decay implements Section 3.1 directly. In Appendix B the weight increment is $(a/2)(y-f)xx^\top W$ and the bias increment is $-a(y-f)/(4\delta_A)$. Equality of both increments therefore requires $a=4\eta/m$ and $\delta_A=\delta/m$. Appendix Lemma 9 also initializes $b_0=0$. The appendix clock and initialization must be identified when comparing numerical constants. No conversion of $\eta$ between widths is needed in this fixed-width pilot. [HiLD manuscript, (B.2)–(B.3) and Lemma 9](https://openreview.net/pdf?id=Up11AQvPhV)

To compare against the toolkit GF, use $h=\eta/m$, $\delta_{GF}=\delta/m$ and $t=k\eta/m$ at step $k$. The mean Euler increment then matches **both** parameter blocks. With $N$ fresh samples, $k=N/B$ and the terminal GF time is $N\eta/(Bm)$. A shared budget across rates changes the elapsed GF time. In the bounded pilot $\delta=0.05$ is fixed in Section 3.1 units. Rates for Momentum and Muon multiply their respective search directions. The time conversions here use the plain SGD gradient. [Toolkit GF and sample gradients](SGD_MODEL.md) · [Explorer update conventions](OPTIMIZER_DESIGN.md)

## Risk, signal and the initial state

The toolkit uses $\sigma_i=i^{-\beta}$ and $H_{ii}=i^{-\alpha}\mathbf 1_{i\le r}/Z_r$, with $Z_r^2=\sum_{i\le r}i^{-2(\alpha+\beta)}$. Define $M=\Sigma^{1/2}WW^\top\Sigma^{1/2}/m$, $S=\Sigma^{1/2}H\Sigma^{1/2}$, $A=M-S$ and $e=b-\mathrm{tr}(M)$. Gaussian fourth moments give the exact excess risk and constrained floor

$$
R=\|A\|_F^2+e^2/2,\qquad
R_*=\sum_{i=m+1}^r i^{-2(\alpha+\beta)}/Z_r^2.
$$

The expected noisy half-loss is $R+\operatorname{Var}(\epsilon)/2$. Subtracting a condition's fixed floor leaves its minimizing rate unchanged. In the pilot $r,m$ and $\alpha+\beta$ are held fixed, so the floor also agrees across dimensions and spectra. The gradient still depends on $\Sigma$ through $\mathbb E[qxx^\top]=\Sigma^{1/2}(2A-eI)\Sigma^{1/2}$.

For weight entry variance $v$, $\mathbb E M_0=v\Sigma$. Write $s_1=\mathrm{tr}\Sigma$, $s_2=\mathrm{tr}(\Sigma^2)$. Independence of the $m$ columns and the Gaussian fourth moment give

$$
\begin{split}
\mathbb E\|M_0-S\|_F^2 &= \|v\Sigma-S\|_F^2+v^2(s_1^2+s_2)/m,\\
\mathbb E e_0^2 &= 1+(v s_1)^2+2v^2 s_2/m .
\end{split}
$$

Thus standard initialization $v=1/d$ starts with expected student quadratic mean $s_1/d$. The experimental rescaling $v=1/s_1$ makes that mean one, leaves $b_0$ standard normal and changes the initial risk as well as gradient magnitudes. It equals standard initialization under isotropy. Pairing the same underlying Gaussian draws isolates this change when comparing trajectories. Report initial and terminal risk before attributing differences to learning speed.

## Candidate rate scales

**Dimension and trace.** A single step along $x$ multiplies the component of each weight parallel to $x$ by $1-(2\eta/m)q\|x\|^2$. Its magnitude depends on a random residual correlated with the sampled direction. Because $\mathbb E\|x\|^2=s_1$ and $\operatorname{Var}\|x\|^2=2s_2$, $1/s_1$ is a natural *candidate* at fixed $m$ and comparable residual magnitude. For these spectra $\|\Sigma\|_{op}=1$ and $s_1$ equals effective rank. Isotropy gives $s_1=d$, whereas for $0<\beta<1$, $s_1$ grows on the order of $d^{1-\beta}$. An isotropic sweep alone cannot distinguish $1/d$ from $1/s_1$. The theorem's small-step asymptotic regime motivates comparing $1/d$. A constant multiple of $1/d$ in this pilot does not test its little-o hypothesis. [HiLD manuscript, Theorem 1 and Remark 2](https://openreview.net/pdf?id=Up11AQvPhV)

**Batch size.** At fixed state the gradient variance falls by $1/B$. This suggests comparing $\sqrt B/s_1$ for similar one-step RMS noise and $B/s_1$ for similar elapsed drift time per sample. Neither rationale accounts for changing curvature over the path. A third candidate follows from the elementary Gaussian covariance surrogate $\widehat\Sigma=B^{-1}\sum xx^\top$. Independence and Isserlis' identity give

$$
\mathbb E\widehat\Sigma^2=(1+1/B)\Sigma^2+(s_1/B)\Sigma .
$$

For the linear update $u'=(I-s\widehat\Sigma)u$, expand $\mathbb E\|u'\|^2$. Strict conditional mean-square contraction in every direction holds for positive rates below $2B/[s_1+(B+1)\|\Sigma\|_{op}]$ (the endpoint gives equality along a top eigenvector). This motivates the proxy $B/[s_1+(B+1)\|\Sigma\|_{op}]$ up to a calibrated constant. It saturates as $B$ grows. In the quadratic network, the update weights each sample by $q$ and couples it to a changing $W,b$. Transferring this bound to the network would require controlling those residuals. The pilot uses one common calibration condition so scale factors do not absorb every condition's observed optimum.

**Scalar bias.** Freeze $W$. Conditional mean centering gives $\mathbb E[e'\mid b,W]=(1-\eta/\delta)e$. Its linear stability interval is $0<\eta<2\delta$. At $\delta=0.05$ this puts a dimension-independent landmark at 0.1. Coupled runs can explode below it and survive above it for a short horizon. Consequently a measured boundary near 0.1 could reflect scalar feedback as well as the proposed matrix scales. A targeted future control can vary $\delta$ while measuring the weight and bias contributions to $R$ separately.

Holding $W$ fixed also gives an analytically solvable finite-budget control. Set $s=\eta/\delta$, $v_q=2\|A\|_F^2+\mathrm{Var}(\epsilon)$ and $k=N/B$. The bias mismatch is a scalar autoregression driven by a centered mini-batch average of variance $v_q/B$. Conditional on $W,b_0$, for $0<s<2$ its second moment is exactly

$$
\mathbb E[e_k^2]=(1-s)^{2k}e_0^2+
\frac{s}{2-s}\frac{v_q}{B}\left[1-(1-s)^{2k}\right].
$$

The first term is residual initialization error. The second accumulates fresh-sample noise. For small positive $s$, a horizon long enough to suppress the transient in the second term, and $k s^2$ small, the approximating objective is $e_0^2 e^{-2ks}+s v_q/(2B)$. Its positive stationary point is $s=\log(4N e_0^2/v_q)/(2k)$ when $v_q>0$ and the logarithm is positive. This predicts a budget-, batch- and initialization-dependent optimum even in the frozen-weight control. Allowing $W$ to move changes both the drift and the innovation variance.

## What a finite-budget search estimates

For fixed model, noise, initialization law and $N$, the population target over training randomness is $J_N(\eta)=\mathbb E[R(W_{N/B},b_{N/B})]$. Each endpoint evaluates the Gaussian expectation over **test examples** analytically. Averaging over fresh training trajectories still carries sampling error, particularly near instability. The tuner includes finite completed endpoints even after a large excursion. It separately estimates where the observed fraction of adverse paths crosses the configured threshold. An incomplete cohort has no full-cohort endpoint mean. A survivor mean or last finite observation would change the estimand.

Use common initialization and data draws across rates for tuning, then evaluate the chosen rate on disjoint draws. The held-out risk interval describes evaluation variability conditional on the chosen rate. Small cohorts cannot locate rare failures reliably or quantify the full uncertainty in the rate-selection procedure. A boundary optimum or a nonmonotone sequence of stability outcomes deserves a reported search interval and status.

In the toolkit's GF clock $t=kh=k\eta/m$, let $T$ denote the terminal value of that same clock. GF tracking addresses $\sup_{k h\le T}|R_k-R_{GF}(kh)|$ at a **fixed time horizon** with matched initialization and compatible bias timescale. In a stopped bounded region at fixed $d,m,\delta,T$, Lipschitz drift and bounded conditional gradient variance suggest Euler error of order $h$ and accumulated RMS noise of order $\sqrt{h/B}$. Constants can depend on the spectrum and on $\delta$. Tracking a fixed trajectory to a specified accuracy and minimizing endpoint risk after the same number of samples can prefer very different rates.

## Possible proofs

1. **Start with an exact one-step risk identity.** Let $D=\bar g$ and $v_b=\bar u/\delta$ at the current state. Set $C=\Sigma^{1/2}(WD^\top+DW^\top)\Sigma^{1/2}/m$ and $K=\Sigma^{1/2}DD^\top\Sigma^{1/2}/m$. Then for any realized batch and any finite update
   $$
   R' = \|A-\eta C+\eta^2 K\|_F^2+
   \tfrac12[e+\eta(\operatorname{tr}C-v_b)-\eta^2\operatorname{tr}K]^2 .
   $$
   Its linear coefficient after conditional expectation is $-\|\nabla_W R\|_F^2-(\partial_bR)^2/\delta$. Its higher-order coefficients are Gaussian moments conditional on $W,b$. Estimating these coefficients first at initialization and then on a localized path can separate progress from instability. Minimizing the conditional quartic gives a one-step objective. Optimizing $J_N$ additionally requires state evolution.
2. **Track the state-dependent noise.** With $z\sim N(0,I)$, $q=z^\top A z-\operatorname{tr}A-e-\epsilon$. Two Gaussian integrations by parts give
   $$
   \mathbb E[q^2zz^\top]
   =(2\|A\|_F^2+e^2+\operatorname{Var}\epsilon)I+8A^2-4eA .
   $$
   The matrix-gradient second moment in Frobenius norm is $(4/m)\mathbb E[q^2(z^\top\Sigma z)(z^\top Mz)]$. These formulas expose which contractions of $\Sigma$, $M$ and the residual control the noise. For a mean of $B$ gradients, its second moment is the squared mean plus the single-gradient variance divided by $B$.
3. **Control excursions and match budgets.** Stop when weighted student norm or bias mismatch exceeds a specified level. Bound the predictable drift and quadratic variation up to this time, and bound the stopping probability separately using Gaussian quadratic-form tails. An expected-risk result would also require control of the contribution of paths beyond the stopping time. Compare attainable terminal risk at $k=N/B$ against a lower bound on the samples required to develop overlap with the teacher. This keeps finite-dimensional, finite-horizon evidence separate from any proposed asymptotic law.

A scalar example illustrates why tail control matters for the expected-risk target. Take $d=r=m=1$, $H=\Sigma=1$ and zero noise. For $1\le x\le2$, $|b|\le w^2/4$ and $|w|$ sufficiently large, $q=(w^2-1)x^2+1-b$ lies between $3w^2/4$ and $5w^2$. The recursion then gives $|w'|\ge\eta |w|^3$ and $|b'|\le(1/4+5\eta/\delta)w^2$. Choose $L$ large enough that $|w|\ge L$ preserves $|b'|\le (w')^2/4$ and $L\sqrt\eta>1$. Gaussian initialization gives the starting region positive probability. The event that the next $k$ inputs all lie in $[1,2]$ has probability $p^k$ with $p>0$. On this event the risk eventually grows at least as a constant times $(L\sqrt\eta)^{4\cdot3^k}$. Thus for the scalar example and any fixed positive rate, even very unlikely starts and inputs can make the unrestricted mean grow for long horizons. Every fixed finite-horizon risk has finite moments, since it is a polynomial of finitely many Gaussian draws. This example explains why reporting the fraction of adverse trajectories alongside endpoint means matters. It supplies no estimate of how often such events occur in the pilot.

## Numerical checks of the identities

Five-node Gaussian quadrature in each coordinate at $d=m=2$, $\Sigma=\mathrm{diag}(1,0.3)$ and $S=\mathrm{diag}(0.96,0.28)$ gives expected initial risks of 1.4235 (standard initialization) and 2.18378698225 (trace-rescaled), with absolute integration errors below $5.6\times10^{-15}$ using the toolkit risk evaluator. The largest absolute entry errors for the residual-weighted Gaussian moment and the size-two sample covariance moment were below $1.4\times10^{-15}$. Across three rates the one-step quartic agreed with Explorer SGD followed by exact population risk evaluation within $1.2\times10^{-16}$. Run `python -m pytest -q tests/test_lr_identities.py` to repeat the seven checks. [Identity tests](../tests/test_lr_identities.py)

The bounded pilot varies dimension, spectral shape, budget, batch size and weight variance. The width and rank remain fixed, and each intervention covers only a few settings. A larger study would need to separate width-dependent rate conventions, rare instability events, the fast bias timescale, and initialization effects before interpreting a fitted exponent.
