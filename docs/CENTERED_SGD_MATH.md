# Online SGD with exact population centering

The centered student subtracts its known Gaussian population mean on every prediction. This eliminates a scalar dynamical variable and changes the derivative of the sample prediction. A second control uses the same centered residual with the original raw weight derivative. The two updates have the same conditional mean at a given weight matrix and different stochastic fluctuations.

## Objective, units and updates

Let $m=r_s$, $G=WW^\top/m$, $x=\Sigma^{1/2}z$ with $z\sim N(0,I_d)$, and $H$ denote the toolkit's normalized diagonal teacher. The label is $y=x^\top Hx-\operatorname{tr}(\Sigma H)+\epsilon$, with independent centered observation noise of variance $\sigma_\epsilon^2$. Define

$$
v=\operatorname{tr}(\Sigma G),\qquad U=\Sigma^{1/2}W/\sqrt m,\qquad
S=\Sigma^{1/2}H\Sigma^{1/2},\qquad A=UU^\top-S .
$$

The centered prediction is $x^\top Gx-v$. Its residual $q=z^\top Az-\operatorname{tr}A-\epsilon$ has mean zero at each fixed $W$. Gaussian fourth moments give

$$
F(W)=\tfrac12\mathbb E q^2-\tfrac12\sigma_\epsilon^2=\|A\|_F^2,\qquad
\nabla_W F=\frac4m\Sigma^{1/2}A\Sigma^{1/2}W .
$$

The joint objective is $R(W,b)=F(W)+(b-v)^2/2$. Exact centering attains its minimum over $b$ at every $W$. Since $UU^\top$ is positive semidefinite of rank at most $m$, the constrained risk floor remains the sum of squares of the weighted teacher eigenvalues beyond the first $m$. When $m<r$ that floor can sustain stochastic gradients even with noiseless labels. [Original model and floor](LR_THEORY.md)

The matrix update is $W'=W-\eta g$ for a raw learning rate $\eta$. Let $h=2/m$. The following expressions use the same pre-update weight and training example.

| Arm | Residual | Weight estimator $g$ | Scalar treatment |
|---|---|---|---|
| Joint two-timescale | $q_b=q-(b-v)$ | $h q_b\,xx^\top W$ | $b'=b+(\eta/\delta)q_b$ |
| Centered | $q$ | $h q(xx^\top-\Sigma)W$ | $v(W)$ is part of the predictor |
| Oracle raw | $q$ | $h q\,xx^\top W$ | use $b=v(W)$ with its derivative held fixed for this update, then recenter at the next $W$ |

Differentiating $v(W)$ gives $2\Sigma W/m$. For any batch, the correction relative to the raw estimator is $-h\bar q\,\Sigma W$. Subtracting the empirical mean of the residuals would define a different loss, and at batch size one would erase the learning signal. Both centered arms instead use the known *population* trace. For a fixed sample, differentiating the full centered loss gives the centered row of the table. For a fresh sample $\mathbb E q=0$ and $\mathbb E[qzz^\top]=2A$. Thus each centered arm has mean update $-\eta\nabla_W F$. The joint arm has mean matrix gradient $\nabla_W F-h(b-v)\Sigma W$.

## Population gradient flow

In raw time $\tau=k\eta$, the mean-field vector field for both bias-free arms is

$$
\partial_\tau W=-\nabla_W F=-\frac4m\Sigma(G-H)\Sigma W,\qquad
\partial_\tau F=-\|\nabla_W F\|_F^2 .
$$

In toolkit GF time $t=\tau/m$, the vector field is $-m\nabla_W F$ and the energy dissipation rate is $-m\|\nabla_W F\|_F^2$. The joint paper flow has this same matrix direction **at** $b=v(W)$. The joint bias velocity vanishes there while $dv/dt=2\langle\Sigma W,\partial_tW\rangle_F/m$ can be nonzero. A joint integration started balanced therefore generally leaves the balanced surface. The full joint raw-to-toolkit conversion also requires $\delta_{\rm GF}=\delta/m$. The finite-sample, fixed-budget comparison uses raw $\eta$ and samples processed throughout. Equality of the conditional vector field makes no promise about finite-rate tracking. The legacy raw-flow helper reports $2F$ in its output array. The centered pilot reports $F$ in the population half-loss units above. [Toolkit GF source](../src/methods.py) · [Rate conventions](LR_THEORY.md)

An independent solvable flow checks these scalings. In a coordinate-aligned factorization, an active diagonal coordinate with student Gram entry $p_i=w_i^2/m$ evolves as

$$
\partial_\tau p_i=(8/m)\lambda_i^2p_i(H_i-p_i).
$$

Positive $H_i$ gives a logistic solution and $H_i=0$ gives reciprocal decay. Multiplying the right side by $m$ gives the toolkit-time solution. [Analytic-flow and quadrature tests](../tests/test_centered_sgd_gf.py)

## How the gradient noise changes

All expectations below condition on the same $W$. Put $D=\Sigma^{1/2}W$, $\kappa=\mathbb E q^2=2F+\sigma_\epsilon^2$, and write $\|g\|_{\Sigma^{-1}}^2=\|\Sigma^{-1/2}g\|_F^2$. In these coordinates the two estimators are $h q zz^\top D$ and $h q(zz^\top-I)D$. Gaussian integration by parts gives

$$
\mathbb E[q^2(zz^\top-I)]=8A^2 .
$$

Indeed $\mathbb E[(z_i z_j-\delta_{ij})q^2]=\mathbb E[\partial_i\partial_j q^2]$. The Hessian equals $8(Az)(Az)^\top+4qA$, whose expectation is $8A^2$. Expanding the difference of the two squared gradient norms yields

$$
\mathbb E\|g_{\rm oracle}\|_{\Sigma^{-1}}^2-\mathbb E\|g_{\rm centered}\|_{\Sigma^{-1}}^2
=h^2\!\left(\kappa\|D\|_F^2+16\|AD\|_F^2\right).
$$

The same identity holds for the difference of the total variances in this norm because the means agree. For an average of $B$ independent samples the variance difference is divided by $B$. This is a sign-definite same-state effect in a specified metric. In a particular direction $P$ in these coordinates the difference of variances is $h^2(\kappa u^2+16u w)$ where $u=\langle D,P\rangle_F$ and $w=\langle A^2 D,P\rangle_F$. When $D$ and $A^2D$ are linearly independent one can choose $P$ with $u=1$ and $w<-\kappa/16$. Thus some directions can have greater variance after centering. Actual risk weights directions differently and includes higher powers of the step.

In fact, for either estimator set $L=\Sigma^{1/2}g/\sqrt m$, $C=UL^\top+LU^\top$, $K=LL^\top$. The next weighted residual is $A'=A-\eta C+\eta^2K$. Expanding gives the exact one-step feature drift

$$
\mathbb E(F'-F)=-\eta\|\nabla_W F\|_F^2
+\eta^2\mathbb E[\|C\|_F^2+2\langle A,K\rangle_F]
-2\eta^3\mathbb E\langle C,K\rangle_F+\eta^4\mathbb E\|K\|_F^2 .
$$

The different directions and magnitudes of $L$ affect each remainder term. An improvement in one gradient variance statistic alone cannot order risk-optimal rates or probabilities of completing a given sample budget.

## An exact example of residual dimension dependence

Start at a teacher and student supported on the first $d_0$ coordinates. Embed them into $d_0+|J|$ dimensions with **zero** student rows and teacher entries on a new coordinate set $J$, leaving all head eigenvalues and the normalized teacher unchanged. Give the tail independent Gaussian coordinates with covariance eigenvalues $\lambda_j>0$. Couple the head example and label noise. Both bias-free estimators have the same $q$ as in the smaller model. For each estimator separately the head update is identical to its smaller-model update $U'_h$. The updated whitened tail is

$$
U'_J=-v_J a^\top,\qquad (v_J)_j=\lambda_j z_j,\qquad
a=\frac{2\eta}{m\sqrt m}\,q\,W_h^\top x_h .
$$

This follows because the $\Sigma W$ correction has zero tail rows before the update. The cross blocks of the new weighted residual are $-U'_h a\,v_J^\top$ and its transpose. The tail block is $\|a\|^2v_Jv_J^\top$. Hence conditional on the head example and label noise, the extra expected next-step feature risk is exactly

$$
\mathbb E_J(F'_{\rm extended}-F'_{\rm head})
=2s_{2,J}\|U'_h a\|^2+(s_{2,J}^2+2s_{4,J})\|a\|^4,\qquad
s_{k,J}=\sum_{j\in J}\lambda_j^k .
$$

Here $\mathbb E\|v_J\|^2=s_{2,J}$ and $\mathbb E\|v_J\|^4=s_{2,J}^2+2s_{4,J}$. The increase is strict for any positive rate when $a$ is nonzero with positive probability. Initial risks agree, so augmenting this fixed state can only shrink the set of rates with negative conditional expected feature drift. For an isotropic tail with unit eigenvalues $s_{2,J}=|J|$. For eigenvalues $j^{-\beta}$ it is $\sum_{j\in J}j^{-2\beta}$. In particular, when $\beta>1/2$ this latter sum remains bounded as the tail grows. At the same $d$ a more weakly weighted tail produces less injected feature risk in this construction. [Exact padding check](../tests/test_centered_sgd_gf.py)

The padded calculation proves a local mechanism by which dimension and covariance anisotropy can persist after bias removal. The pilot uses dense Gaussian $W_0$ with entry variance $1/d$, so changing $d$ also changes initial feature strength and the distribution of directions encountered later. With standard initialization, $\mathbb E[\operatorname{tr}(UU^\top)]=\operatorname{tr}(\Sigma)/d$. Quantitative claims about reliable learning rates over full trajectories need the distribution of these states, their stochastic residuals, and their excursions. Neither the variance identity nor the padded example supplies a universal rate as a function of dimension.
