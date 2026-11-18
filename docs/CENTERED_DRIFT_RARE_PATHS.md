# A scalar obstruction to global expected progress at a fixed learning rate

**Proposition.** In noiseless exact-centered online SGD with $d=r_s=1$, covariance $\lambda>0$, teacher $H\ge0$, fresh independent Gaussian inputs and any constant raw rate $\eta>0$, assume $w_0\ne0$ and $w_0^2\ne H$. Every finite-step expected feature risk is finite, and
$$
\lim_{n\to\infty}\mathbb E F(w_n)=+\infty.
$$
This includes rates giving strict expected descent at the initial state. The assumptions exclude the absorbing states $w=0$ and $w^2=H$.

**Update.** Write $x=\sqrt\lambda\,z$, with $z$ standard normal. The centered residual is $(w^2-H)\lambda(z^2-1)$ and its derivative in $w$ is $2w\lambda(z^2-1)$. The sample half-squared loss and the population feature risk therefore give
$$
w_{k+1}=w_k\big[1-a(w_k^2-H)(z_{k+1}^2-1)^2\big],
\qquad a=2\eta\lambda^2,\qquad F(w)=\lambda^2(w^2-H)^2.
$$
In particular $F'(w)=4\lambda^2w(w^2-H)$, so the linear coefficient of the conditional expected change is $-16\lambda^4w^2(w^2-H)^2$. Under the stated initial conditions this is negative. The exact polynomial therefore gives an open interval of initial expected descent at sufficiently small positive rates. [Independent scalar coefficient check](CENTERED_DRIFT_CHECKS.md)

**Growth event.** Put $c=a/4$ and choose a finite $M$ with $M^2\ge2H$ and $cM^2>1$. Since $w_0(w_0^2-H)\ne0$, the magnitude of the first update grows without bound as $|z_1|\to\infty$. Thus $q=\Pr(|w_1|\ge M)>0$. Whenever $|w_k|\ge M$ and $z_{k+1}^2\ge2$, the quantity $u=a(w_k^2-H)(z_{k+1}^2-1)^2$ obeys $u\ge aw_k^2/2>2$. Consequently
$$
|w_{k+1}|=|w_k|(u-1)\ge c|w_k|^3\ge M .
$$
Set $B=\sqrt c M>1$ and $p=\Pr(z^2\ge2)>0$. The first-step event followed by $n-1$ independent events $z_j^2\ge2$ has probability $q p^{n-1}$. Iterating $\sqrt c|w_{k+1}|\ge(\sqrt c|w_k|)^3$ on this event gives $\sqrt c |w_n|\ge B^{3^{n-1}}$. There $F(w_n)\ge\lambda^2|w_n|^4/4$. Taking the unconditional expectation yields
$$
\mathbb E F(w_n)\ge q p^{n-1}\frac{\lambda^2}{4c^2}\,
B^{\,4\cdot3^{n-1}}\longrightarrow\infty .
$$
For each finite $n$, $F(w_n)$ is a polynomial of finitely many Gaussian coordinates and all its moments exist.

**Relevance to the pilot.** A small sample of short paths can show consistent progress while the fixed-rate, infinite-horizon mean eventually diverges. The probability of the particular growth event used in the proof decays exponentially with the horizon. The bound supplies no useful failure probability at the pilot budget and makes no almost-sure claim. It motivates a finite-horizon theorem controlling both risk inside a state region and the probability of leaving that region. Horizon-dependent rates, typical or quantile risk, and higher-dimensional mechanisms each require their own analysis.
