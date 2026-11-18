# Paired pilot for exact population centering

The intervention removes the scalar parameter and its timescale. The three cases are the existing joint raw-gradient SGD with scalar step $\eta/0.05$, exact population-centered SGD, and a control whose residual is centered at the current weights while its weight-gradient estimator holds the centering trace fixed. The centered and oracle controls have identical predictions and population objectives at a common $W$. The common cross-method outcome is feature risk $F$. Total risk is also of interest for the original model, whose random initial bias can make initial total risk substantially larger.

Validate the sample and population derivatives, Gaussian unbiasedness, and the deterministic gradient flow before running the trajectories. Keep the existing teacher normalization, rank floor, random initialization and stream generators. Use the matrix rate $\eta$ multiplying the raw gradient in every case.

## Fixed experiment

| Quantity | Values |
|---|---|
| Dimension | 16 and 32 |
| Covariance decay $\beta$ | 0 and 0.6, with $\alpha=0.7-\beta$ |
| Rank and width | $r=8$, $r_s=4$ |
| Matrix rate $\eta$ | 0.008, 0.016, $0.016\sqrt2$, 0.032 |
| Horizon | 256 fresh online examples, zero observation noise |
| Independent repetitions | 12 per cell, seed roots 67101 for initialization and 67102 for samples |

The weighted teacher spectrum and theoretical floor agree across the four model conditions. Within a dimension each replicate uses the same initial weights and underlying standard normals across methods, rates and spectra. The draws for the two dimensions are independently namespaced. Variances of the initial weights are $1/d$ as in the paper. Since the distribution of the initial weighted student changes with spectrum and dimension, this is a comparison under the standard initialization policy. The model dimensions are small enough to replay the pilot on a laptop. A short timing probe using separate seeds precedes the fixed pilot.

## Readouts

- Score feature risk and each model's total risk at every update. Apply the established 256-step reliability rule to each. Count nonfinite failures and finite excursions separately, including excursions in the finite prefix before a failure. The joint progress event requires completion, no excursion above ten times the larger of one and initial risk, lower terminal risk, and quarters 3 and 4 each improving on both initial risk and the first-quarter mean.
- Report event counts and exact pointwise binomial intervals over the 12 independent replicate IDs. Use paired intervals for within-dimension differences and independent-sample uncertainty for cross-dimension differences. A path with an unavailable endpoint counts as a progress failure. A mean terminal feature risk or mean paired difference requires the complete planned cohort. Plot feature-risk medians with the denominator visible where needed to interpret failures.
- Compare rates on this finite grid at this horizon. Retain the original progress-probability target of 0.70 and its one-sided exact 95% lower confidence bound. Intervals at individual rates do not provide simultaneous confidence in the location of a boundary. Dependencies on dimension, spectrum and initialization beyond these four model cells remain open.
- At each common initialization, compute the conditional squared Frobenius norms of the centered and oracle stochastic gradients, their shared population signal, and their variance traces. These calculations integrate over a fresh Gaussian example and introduce no training runs. They connect the achieved progress to the gradient noise remaining after centering.

## Follow-up specified after the primary pilot

The primary comparison fixes the largest covariance eigenvalue at one. The two spectra therefore differ in total variance. At $d=32$ the primary study found nonfinite paths for centered isotropic SGD at 0.032 while every decaying-spectrum path made progress. To distinguish a change in trace from a change in spectral shape, run exactly 24 additional centered paths at matrix rates 0.016 and 0.032. Keep the same 12 seeds, weights, standardized Gaussian examples, rank, width and budget. Let the flat covariance have all eigenvalues equal to the mean of the 32 decaying eigenvalues. Divide its original isotropic raw teacher by this scalar so that the weighted teacher spectrum, responses for the same standardized input, and risk floor agree. Compare paired feature progress and terminal risk to the two existing spectra. The largest eigenvalue, spectral shape and the alignment of stronger modes with the teacher can still differ at matched trace. These settings reuse the primary data and are an exploratory control.
