# Fixed sample count and fixed GF time in online SGD

With 256 examples, increasing the matrix rate from 1/512 to 1/32 reduced mean terminal risk from 0.929 to 0.582 on six paired runs. On the same runs, it increased mean risk tracking error from 0.029 to 0.403 at a common time horizon. These are two measurements of the same SGD trajectories. [Figure and source data](../results/lr_tracking/)

![Terminal risk at 256 samples and error against population gradient flow at common times](../results/lr_tracking/tracking.png)

## Which time is held fixed?

Let $m=r_s$ and let $s=k\eta$ be time in units of the manuscript's raw matrix gradient. The Section 3.1 updates use matrix rate $\eta$ and scalar rate $\eta/\delta$. Their mean drift per unit $s$ is $(-\nabla_W R,-\partial_b R/\delta)$. The toolkit solver evolves $(-m\nabla_W R,-\partial_b R/\delta_{GF})$ in its own time $t$. Passing $t=s/m$ and $\delta_{GF}=\delta/m$ to the solver therefore matches both coordinates. The five positive rates use the exact same initialization and data stream within each replicate. [Manuscript, Section 3.1](https://openreview.net/pdf?id=Up11AQvPhV) · [Mapping test](../tests/test_lr_tracking.py)

The preregistered-in-code grid was $\eta\in\{1/512,1/256,1/128,1/64,1/32\}$, with $d=32$, $r=8$, $m=4$, $\alpha=0.1$, $\beta=0.6$, batch size 1, standard manuscript initialization and $\delta=0.05$. Six fresh paired replicates used seed roots 41901 and 41902, separate from the primary pilot. Each trajectory ran to 256 samples. The tracking calculation compares SGD and GF at the four positive times $s=j/16$, $j=1,2,3,4$. All observations fall exactly on SGD steps. Per path the error is the square root of the mean squared difference over those times, separately for risk and signed centering mismatch. The table averages these errors over paths. [Design](../results/lr_tracking/design.json) · [Per-replicate measurements](../results/lr_tracking/replicates.csv)

| Matrix rate | Samples to reach $s=0.25$ | Mean risk at 256 samples | Risk tracking RMSE | Mismatch tracking RMSE |
|---:|---:|---:|---:|---:|
| 1/512 | 128 | 0.929 | 0.029 | 0.170 |
| 1/256 | 64 | 0.918 | 0.044 | 0.232 |
| 1/128 | 32 | 0.841 | 0.084 | 0.354 |
| 1/64 | 16 | 0.647 | 0.343 | 0.591 |
| 1/32 | 8 | 0.582 | 0.403 | 0.758 |

All 30 paths completed within the Explorer's growth criterion. Comparing the two prespecified extreme rates using within-replicate differences, 1/32 minus 1/512 gave a terminal-risk difference of −0.347 (95% paired $t$ interval −0.488 to −0.207) and a risk-tracking-error difference of +0.373 (0.137 to 0.610). The figure shows pointwise 95% $t$ intervals for the means. Both estimates describe this model, seed sample, grid and horizon. A theoretical tracking rate would also require specifying a target error, probability, dimension regime and time range. The [primary pilot](LR_PILOT.md) selected rates on separate tuning seeds. [Pointwise intervals](../results/lr_tracking/summary.csv) · [Matched observations](../results/lr_tracking/tracking.csv)

The dense reference integrates the population gradients with RK45. The optimized reference integrates the low-rank field with DOP853. Both used relative tolerance $10^{-11}$ and absolute tolerance $10^{-13}$. Across the six initializations and five observation times their maximum absolute differences were $1.78\times10^{-11}$ in risk and $6.45\times10^{-11}$ in centering mismatch. [Reference cross-check](../results/lr_tracking/gf_crosscheck.csv)

## Reproduction

Run from the project root with the base Python requirements installed. Use a fresh output directory.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m scripts.lr_tracking --output results/my-tracking-run
```

The driver writes the design, full Explorer bundle, matched GF checkpoints, replicate summaries, reference differences and figure. [Driver](../scripts/lr_tracking.py)
