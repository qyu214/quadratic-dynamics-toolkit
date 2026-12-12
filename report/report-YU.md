# Quadratic Network Learning Dynamics

Qingyuan Yu · STATS 607 Final Project · December 2026

## 1. Motivation

My research focuses on learning dynamics in quadratic neural networks. In my
previous projects, I developed simulation code to study how input anisotropy,
network width and learning rate affect training. However, running and comparing
these experiments required separate scripts and careful tracking of experimental
settings. Small differences in initialization or numerical settings could make
the results difficult to compare.

For my final project, I extended this code into a reusable experiment toolkit.
My goal was to make experiments easier to configure, reproduce and validate,
while improving their computational efficiency. I demonstrate the toolkit
through gradient-flow experiments and a study of SGD learning rates under a
fixed sample budget. Other researchers and students can use the same workflow
to compare learning dynamics or adapt it to their own simulations.

## 2. Project Description

The input is Gaussian with diagonal covariance \(\Sigma_{ii}=i^{-\beta}\).
The rank-\(r\) teacher is diagonal, with entries proportional to
\(i^{-\alpha}\) for \(i\le r\), normalized so that
\(\|\Sigma^{1/2}B\Sigma^{1/2}\|_F=1\).
For student weights \(W\in\mathbb R^{d\times r_s}\), define
\(G=WW^\top/r_s\) and \(e=b-\operatorname{tr}(\Sigma G)\). The population risk is

\[
R(W,b)=\|\Sigma^{1/2}(G-B)\Sigma^{1/2}\|_F^2+\tfrac12e^2.
\]

The student weights form a full matrix. The normalized spectral tail beyond
rank \(r_s\) gives an attainable approximation floor. Subtracting this floor
from risk separates representational error from the remaining finite-time
optimization error.

Projects 2 and 3 supplied the model, dense reference, optimized low-rank vector
field, initialization convention and initial parallel runner. The final project
adds configurable experiments, command-line tools, numerical checks, and saved
result bundles. A JSON file specifies
the model, solver and comparison settings; the runner saves seeds, trajectories,
summaries, figures and environment information. The final experiments expand
the original gradient-flow example and study SGD rates at a fixed sample budget.

The numerical additions address two different costs. A low-rank risk identity
avoids forming a dense student Gram matrix, with a residual-block fallback when
subtraction would lose precision. Optional streaming evaluates requested
outputs without retaining the whole sequence of sampled weight matrices or
restarting the adaptive solver. RK45 remains the default at `rtol=1e-8` and
`atol=1e-10`. The course techniques used here include NumPy array programming,
SciPy integration, modular interfaces, reproducible random streams, profiling,
parallel execution, automated tests and numerical convergence checks.

SGD uses fresh Gaussian mini-batches and the same half-squared-loss convention.
The reported learning rate \(h\) is a gradient-flow time increment: the weight
step uses \(hr_s\), and the bias step uses \(h/\delta\), with \(\delta=0.05\).
I compare SGD runs after the same number of samples.

## 3. Results and Demonstration

For gradient flow, \(d=256,r=128,T=80\), with 32 initializations per condition.
Experiment A fixes \(r_s=32,\alpha+\beta=0.7\). At beta 0.1, 0.35 and 0.6,
mean risks were 0.096577, 0.099720 and 0.118279, above the same floor 0.095632.
Larger beta gave slower convergence toward this common floor over the observed
horizon. With paired initializations, the beta 0.6-minus-0.1 risk difference was
0.021703, with 95% interval [0.021318, 0.022088].

![Gradient flow: anisotropy changes the gap above a common floor; width changes both approximation and optimization error. Shading and error bars are pointwise 95% t intervals.](../results/final_gradient_flow/figures/report_gradient_flow.png)

Experiment B fixes alpha=beta=0.35. Increasing width from 8 to 64 lowered the
approximation floor from 0.256036 to 0.041417 and mean risk from 0.256410 to
0.051941. The remaining optimization error increased from 0.000374 to 0.010524:
wider students represented more of the teacher but remained farther from their
own floor at \(T=80\). Initialization satisfies \(\mathbb{E}[WW^\top/r_s]=I/d\) at every width.

For SGD, I fixed \(d=64,r=32,r_s=16\), alpha=beta=0.35, batch size 128 and
65,536 samples (512 updates). Eighteen rates each used 32 replicates, paired
across rates; eight rates then used 32 independent validation replicates.

![Fixed-budget SGD: the full grid and the low-risk region. Intervals are pointwise 95% t intervals; the selected rate is frozen before independent validation.](../results/fixed_budget_primary_20261211/figures/report_learning_rate.png)

Among the 18 tested rates, h=0.055 had the lowest main-experiment mean risk.
Its validation mean was 0.096765
[0.094811, 0.098720], above the floor 0.077850. The paired difference
between 0.05 and 0.055 was 0.000034 [-0.000641, 0.000710], so these data do
not distinguish them. Risk rose sharply beyond the low-risk region around
0.05–0.06. At h=0.1 all 32 runs diverged numerically.

**Measured trade-off.** The saved macOS benchmarks show two benefits of the
numerical changes. At \(d=2048,r_s=32\), low-rank risk evaluation and compact
teacher storage reduced the RK45 trajectory runtime from 0.262 to 0.086 seconds,
about a 3.1-fold speedup. For the nine-trajectory GF example below, streaming
mainly reduced memory. Measurements use one worker and one BLAS thread; the
table reports medians over three runs.

| Measurement | Retained RK45 | Streaming RK45 |
| --- | ---: | ---: |
| Simulation and row collection | 2.462 s | 2.509 s |
| Complete experiment, including figures | 3.023 s | 3.067 s |
| Simulation-phase peak RSS | 199.7 MiB | 174.0 MiB |
| Accumulated sampled-weight array | 10.06 MiB | 0 MiB |

Streaming reduced measured peak memory by about 13% and was about 2% slower.
In a separate case with \(d=512,r_s=128\) and 501 saved time points, retained
and streaming peak RSS were 637.7 and 93.8 MiB. Streaming therefore helps most when
many large weight matrices would otherwise be kept for later evaluation.

Retained and streaming outputs agreed exactly in the nine-trajectory check,
with the same 53,154 right-hand-side evaluations. Tightening the tolerances
changed saved-grid risk by at most \(1.65\times10^{-7}\) and bias mismatch by
\(6.93\times10^{-7}\). The submission example independently constructs the
rank floor, checks output counts and finite values, then replays the resolved
configuration. `make submission-demo` runs this small example; the 32-seed
studies are separate commands.

## 4. Lessons Learned

The main challenge was improving computational efficiency without sacrificing
numerical accuracy. The low-rank risk identity is fast but can lose precision
when subtracting nearly equal terms. Keeping an independent dense reference
helped me check the implementation and develop a more stable alternative.
Profiling also showed that storing intermediate weight matrices could be a
major memory cost, while adding more parallel workers did not necessarily
improve performance.

This course changed how I organize my research code. Previously, I used
separate scripts for different experiments. Using configuration files, explicit
random seeds and automated tests made it easier to compare results and reproduce
earlier experiments. The SGD study also showed me why it is important to
evaluate a selected learning rate on independent random seeds and keep track
of unstable runs.

I plan to use this workflow in my future research, both to extend the current
quadratic network experiments and to study other models.

**AI assistance.** I used ChatGPT to support code development, computational
experiments, and report writing.
