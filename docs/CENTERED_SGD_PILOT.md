# How much learning-rate sensitivity remains after population centering?

**Removing the scalar bias left a strong dependence on the covariance spectrum, dimension and matrix learning rate.** At $d=32$ and $\eta=0.032$, all 12 centered trajectories became nonfinite under unit isotropic covariance. With covariance eigenvalues $j^{-0.6}$, all 12 centered trajectories made sustained progress through 256 fresh samples. The oracle control shows that the choice of stochastic weight estimator can matter even when the predictor, population objective and mean gradient are identical.

## The three updates

All methods use the same half-squared loss convention, normalized centered Gaussian teacher, and raw weight step $W'=W-\eta g$. The original joint model learns $b$ with step $\eta/0.05$. The centered model uses $b(W)=\operatorname{tr}(\Sigma WW^\top)/m$ in every prediction, where $m=r_s$. Differentiating this trace gives the centered sample gradient

$$
g_{\rm centered}=\frac{2}{m}(f_W(x)-y)(xx^\top-\Sigma)W .
$$

The oracle control uses the same residual and holds the trace fixed in the derivative, giving $g_{\rm oracle}=(2/m)(f_W(x)-y)xx^\top W$. Since the residual has zero conditional mean at a fixed $W$, both estimators average to the same population gradient. They can follow different finite-step trajectories from the very first example. The population flow in raw time $\tau=k\eta$ is $\dot W=-\nabla F$. In toolkit time $t=\tau/m$ it is $\dot W=-m\nabla F$. The joint trajectory initialized with a balanced bias generally departs from balance as the weights move. [Derivation and GF validation](CENTERED_SGD_MATH.md) · [Public centered-model functions](../src/centered_sgd.py)

The common outcome is the exact, noise-free feature risk $F=\|\Sigma^{1/2}(WW^\top/m-H)\Sigma^{1/2}\|_F^2$. Both bias-free models have total risk $F$. The joint model has total risk $F+(b-b(W))^2/2$. Comparing $F$ prevents the joint model's extra initial bias error from making progress look easier. The weighted teacher and rank floor, 0.149947, are the same throughout the pilot. [Resolved configurations](../results/centered_sgd_pilot/plan.json)

## Fixed pilot at 256 online samples

We used rank eight, width four, independent $N(0,1/d)$ entries in $W_0$, independent $N(0,1)$ initial joint bias, zero observation noise, and $\alpha+\beta=0.7$. Each model/rate cell used 12 independent seeds. Within a dimension, every method, rate and spectrum shared weights and standardized Gaussian examples. Dimensions used separate random streams. We measured exact risks at every step. A successful trajectory must finish, avoid an excursion above $10\max(1,F_0)$, end below $F_0$, and have third- and fourth-quarter mean risks below both $F_0$ and the first-quarter mean. The same definition applied to each model's total risk is available in the output. [Prespecified design](CENTERED_SGD_DESIGN.md) · [Every finite state](../results/centered_sgd_pilot/trajectories.csv.gz)

The table gives feature-progress counts for centered SGD out of 12 trajectories per cell.

| $d$ | $\beta$ | $\eta=0.008$ | $0.016$ | $0.02263$ | $0.032$ |
|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 12 | 12 | 11 | 11 |
| 32 | 0 | 12 | 10 | 3 | 0 |
| 16 | 0.6 | 12 | 12 | 12 | 12 |
| 32 | 0.6 | 12 | 12 | 12 | 12 |

At unit isotropic $d=32$, three of the 12 centered runs became nonfinite at 0.02263, and another finished with a finite excursion. At 0.032 all 12 became nonfinite between updates 43 and 209. At the same rate, increasing dimension from 16 to 32 lowered the observed isotropic progress fraction by 0.917, with a conservative independent-sample 95% interval of [−0.999, −0.267]. Changing the spectrum from flat to decaying at $d=32$ increased it by 1.0, with a conservative paired interval of [0.388, 1.000]. The primary spectra fix the top eigenvalue at one and differ in total input variance. The matched-trace control below addresses that distinction. [Pairing and uncertainty](../results/centered_sgd_analysis/contrasts.csv)

![Feature-progress fractions at four rates for all three SGD estimators with exact binomial intervals](../results/centered_sgd_analysis/progress.png)

For the established 70% reliability target, a rate qualifies when its one-sided exact 95% lower confidence bound reaches 0.70. With 12 seeds, 12/12 passes (lower bound 0.779) and 11/12 is inconclusive (0.661). For centered isotropic SGD the largest tested qualifying rates were therefore 0.016 at $d=16$ and 0.008 at $d=32$. All four tested rates qualified for centered SGD on the decaying spectrum. The upper boundary there is unresolved. These are pointwise comparisons from a finite grid and horizon. [Rate summaries and confidence intervals](../results/centered_sgd_analysis/rates.csv)

## Feature trajectories and the oracle control

| At $\eta=0.032$ | Joint | Centered | Oracle raw |
|---|---:|---:|---:|
| $d=16,\ \beta=0$, feature successes / 12 | 1 | 11 | 4 |
| $d=32,\ \beta=0$, feature successes / 12 | 0 | 0 | 0 |
| $d=16,\ \beta=0.6$, mean final $F$ | 0.410 | 0.374 | 0.391 |
| $d=32,\ \beta=0.6$, mean final $F$ | 0.501 | 0.459 | 0.472 |

At $d=16$ with isotropic inputs, the joint, centered and oracle models had six, one and one nonfinite paths respectively at 0.032. The two bias-free arms had different success counts among their finite trajectories. The paired centered-minus-oracle progress difference was +0.583 with a conservative 95% interval [−0.062, 0.872]. At $d=32$ with isotropic inputs the oracle's sole finite endpoint exceeded $10^{82}$, so completion alone would miss an important kind of instability. Terminal risk means require the entire planned cell to finish. All finite prefixes, nonfinite statuses and over-threshold excursions are retained. [Per-run endpoints and failure steps](../results/centered_sgd_pilot/runs.csv)

On the decaying spectrum every primary trajectory finished. For centered $d=32$ SGD, raising the rate from 0.008 to 0.032 reduced mean final feature risk from 0.666 to 0.459, a paired change of −0.207 [−0.295, −0.118]. At the faster rate the centered-minus-joint difference was −0.042 [−0.066, −0.018] in **feature** risk; joint mean **total** risk was 0.685. The centered-minus-oracle feature difference was −0.013 [−0.034, 0.007]. The colored data support a feature-risk improvement over joint SGD at this setting. Their uncertainty allows either ordering of the two bias-free estimators. Intervals for means are pointwise Student intervals on paired seeds, or Welch intervals across dimensions. Rare paths can make mean estimates noisy. [Contrasts](../results/centered_sgd_analysis/contrasts.csv)

![Feature-risk trajectories under matched online examples. Medians stop once any planned replicate fails](../results/centered_sgd_analysis/feature_paths.png)

## Holding total input variance fixed

After the primary pilot, we ran 24 additional centered trajectories at $d=32$. The new isotropic covariance was $sI$, where $s=\operatorname{tr}(\Sigma_{\beta=0.6})/32=0.253426$. Its trace was 8.10964, equal to the decaying spectrum. We divided the original flat teacher by $s$ so that the weighted teacher spectrum, the labels for each shared standardized example, and the rank floor were preserved. All three conditions used the same raw $W_0$ and matrix step. [Control plan and seeds](../results/centered_trace_control/plan.json)

| Covariance at $d=32$ | Successes at 0.016 | Mean final $F$ at 0.016 | Successes at 0.032 | Mean final $F$ at 0.032 |
|---|---:|---:|---:|---:|
| Unit isotropic | 10/12 | 0.833 | 0/12 | Unavailable, all nonfinite |
| Isotropic, matched trace | 12/12 | 0.925 | 12/12 | 0.822 |
| Decaying, equal trace | 12/12 | 0.525 | 12/12 | 0.459 |

Reducing total variance while retaining a flat spectrum removed all observed nonfinite failures at 0.032. The **equal-trace** spectra both met the progress rule on every path, but their learning curves differed. At 0.032 the flat spectrum's mean terminal risk was higher by 0.364, paired 95% interval [0.287, 0.441]. The two mean initial risks were 0.976 and 0.919, respectively. After subtracting each replicate's starting risk, the decaying spectrum still gained 0.306 more in feature risk [0.225, 0.387]. The flat-minus-decaying terminal difference at 0.016 was 0.399 [0.345, 0.453]. The observation that stability changed when the isotropic scale changed is evidence against attributing the primary failures solely to anisotropy. At equal trace, spectral shape and its alignment with the fixed weighted teacher still mattered for *how much* the student learned. [Paired terminal contrasts](../results/centered_trace_control/paired.csv) · [Paired risk reductions](../results/centered_sgd_analysis/matched_trace_gains.csv)

![Centered trajectories for unit isotropic, trace-matched isotropic and decaying spectra](../results/centered_sgd_analysis/trace_control.png)

In fact, for $\Sigma=sI$ with the weighted teacher fixed, changing variables to $\widetilde W=\sqrt{s}W$ gives unit-isotropic centered SGD with initial weights $\sqrt{s}W_0$ and raw rate $s\eta$. Rescaling the inputs changes both the initial weighted student and its effective step. The equal-trace comparison also allows the largest eigenvalue and the strength of the teacher-aligned coordinates to vary. These experiments resolve neither a universal threshold nor a unique spectral statistic governing stability.

## Why dimension still enters

Both estimators retain a random matrix factor $xx^\top W$. At the same weights, exact differentiation reduces gradient variance in the covariance-precision norm. The sign in each individual gradient direction can differ. To measure the variation that remains under the pilot's dense initialization, we integrated the squared **Euclidean** sample gradient over a fresh Gaussian observation at each of the actual starting weights. The variance below is $\mathbb E\|g-\nabla F\|_F^2$, averaged over the 12 initializations.

| $d$ | $\beta$ | $\operatorname{tr}\Sigma$ | Centered gradient variance | Oracle gradient variance | Squared population gradient |
|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 16.00 | 56.71 | 60.28 | 0.365 |
| 32 | 0 | 32.00 | 111.01 | 114.84 | 0.362 |
| 16 | 0.6 | 5.72 | 8.45 | 9.21 | 0.100 |
| 32 | 0.6 | 8.11 | 7.45 | 7.88 | 0.057 |

With isotropic inputs, the centered noise almost doubled while the starting squared population gradient was similar. The decaying spectrum showed a different pattern. These are initial-state diagnostics. A finite-step stability theorem also needs the directions of updates and the states visited later. [Per-initialization moments](../results/centered_sgd_analysis/initial_gradient_moments.csv)

There is an exact example isolating dimension from the bias. Append independent coordinates to a fixed teacher and a student with zero weights in those coordinates. A single SGD update can place random weight in all the new coordinates, even though their teacher signal is zero. For both centered and oracle SGD, the expected extra feature risk contains positive terms proportional to $\sum_{j\in J}\lambda_j^2$ and $(\sum_{j\in J}\lambda_j^2)^2+2\sum_{j\in J}\lambda_j^4$. The first sum grows with an isotropic tail and remains bounded for $\lambda_j=j^{-0.6}$. This proves a one-step dimension effect in that embedded state. The observed pilot uses dense weights with dimension-dependent initialization and has a 256-step horizon. Extrapolating a rate law between those settings would require additional analysis. [Tail-injection proof and limitations](CENTERED_SGD_MATH.md)

## Reproduction and verification

The primary single-thread pilot took 5.63 seconds for 576 paths and saved 139,432 finite states. The subsequent 24 trace-matched paths took 0.40 seconds. The fixed plans distinguish this follow-up from the primary experiment. These are measurements on the recorded arm64 machine. Each run writes to a fresh directory. [Primary environment](../results/centered_sgd_pilot/metadata.json) · [Control environment](../results/centered_trace_control/metadata.json)

~~~bash
git switch feature/centered-sgd-mechanism
# In the project's Python environment
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.centered_sgd_pilot --output results/my-centered-pilot
python -m scripts.centered_trace_control --source results/my-centered-pilot --output results/my-centered-trace
python -m scripts.report_centered_sgd --input results/my-centered-pilot --trace-control results/my-centered-trace --output results/my-centered-analysis
python -m scripts.verify_centered_joint_replay results/my-centered-pilot
make test
~~~

The baseline suite passed 474 tests. The extended suite passed 506. New tests check predictions and finite differences, exact Gaussian objective and mean gradients with and without label noise, both GF time conventions against analytic solutions, rank-deficient settings, gradient variances, the padded-coordinate calculation, matched data, and failure-aware reporting. The existing Explorer reproduced every population risk and signed bias mismatch at all 45,513 finite states across the 192 joint paths exactly. Failure steps and statuses also agreed. The new centered and oracle paths were independently stepped from their defining formulas in the integration tests. A second end-to-end run reproduced all 600 recorded paths and classifications, and regenerated all analysis tables and three figures byte for byte. [Joint replay results](../results/centered_sgd_pilot/joint_replay.json) · [Independent flow and moment tests](../tests/test_centered_sgd_gf.py) · [Path integration tests](../tests/test_centered_sgd_pilot.py)
