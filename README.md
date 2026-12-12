# Quadratic Network Learning Dynamics

A reproducible toolkit for studying feature learning in quadratic neural networks
with anisotropic Gaussian inputs.

Developed for the University of Michigan STATS 607 Final Project, it studies
how anisotropy and student width affect gradient-flow dynamics, and how learning
rate affects SGD under a fixed sample budget. The submission includes the
[three-page report](report/report-YU.pdf), source code, and a lightweight CPU demo.

## Installation and quick start

Use Python 3.13. From the extracted `quadratic-dynamics-toolkit` directory:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make submission-demo
```

Without Make, run `python -m scripts.submission_demo`. No external dataset, GPU
or account is needed; internet access is needed only for dependency installation.
The demo took **6.24 seconds** on the macOS test machine, including figures and
replay but excluding installation. Runtime varies across machines.

Outputs appear under `results/experiments/submission_demo-*`. Open
`run/figures/learning_curves_loglog.png` and `acceptance.json`. A successful run
records `"status": "passed"` after checking nine trajectories, independent
approximation floors and exact replay from the saved configuration.

Use `make test` for tests, or `make demo-course` for an SGD example comparing
three learning rates at 65,536 samples.

## Key findings

- **Stronger anisotropy left a larger optimization gap.** With `alpha+beta=0.7`,
  the approximation floor stays at 0.095632. At `T=80`, mean risk increased from
  0.096577 at `beta=0.1` to 0.118279 at `beta=0.6`, using 32 paired initializations.
- **Width reduced approximation error but increased the remaining optimization
  gap.** Increasing width from 8 to 64 reduced the floor from 0.256036 to
  0.041417. At `T=80`, the gap above it increased from 0.000374 to 0.010524.
- **Fixed-budget SGD performed best near `h=0.05–0.06`.** At 65,536 samples,
  `h=0.055` had the lowest mean risk among 18 candidates: 0.095129 in the main
  study and 0.096765 in independent validation. Validation did not clearly
  distinguish 0.05 from 0.055; all 32 runs at `h=0.1` became nonfinite.
- **Low-rank computation saved time; streaming saved memory.** At `d=2048, rs=32`,
  low-rank risk evaluation and compact teacher storage reduced a short RK45
  trajectory from 0.262 to 0.086 seconds. Separately, streaming reduced peak
  memory from 637.7 to 93.8 MiB at `d=512, rs=128` with 501 saved outputs.
  These are macOS CPU measurements.

![Gradient-flow learning curves and the effect of student width](results/final_gradient_flow/figures/report_gradient_flow.png)

Gradient flow: the gap above a common floor, and the effect of width on
approximation and optimization error.

![Fixed-budget SGD learning rate versus final population risk](results/fixed_budget_primary_20261211/figures/report_learning_rate.png)

Fixed-budget SGD: the full learning-rate curve and independent validation near
its minimum. Intervals are pointwise 95% t confidence intervals for mean risk.

## Model and implementation

Inputs are Gaussian with `Sigma = diag(i**(-beta))`. The diagonal rank-`r`
teacher has eigenvalues proportional to `i**(-alpha)`, normalized so that
`||Sigma**(1/2) B Sigma**(1/2)||_F = 1`. For student weights `W` and width `rs`,

```text
G = W W.T / rs
R(W,b) = ||Sigma**(1/2) (G-B) Sigma**(1/2)||_F**2
         + 0.5 * (b - trace(Sigma G))**2.
```

The student weights are full matrices. Risk above the attainable rank-constrained
floor measures remaining optimization error. In SGD, `h` is a gradient-flow time
increment; weight and bias step sizes are `h*rs` and `h/delta`.

Projects 2 and 3 supplied the model, dense reference, low-rank vector field and
initial parallel runner. The final project adds configurable experiments, stable
risk evaluation, streaming storage, saved result bundles and automated validation,
along with the expanded scientific studies.

## Scientific experiments

| Study | Design | Details |
| --- | --- | --- |
| A: Anisotropy | d=256, r=128, rs=32; alpha+beta=0.7; beta=0.1, 0.35, 0.6 | [A/B](docs/EXPERIMENT_AB.md) |
| B: Width | d=256, r=128; alpha=beta=0.35; rs=8, 16, 32, 64 | [A/B](docs/EXPERIMENT_AB.md) |
| C: SGD | d=64, r=32, rs=16; alpha=beta=0.35; batch=128; N=65,536 | [C](docs/EXPERIMENT_C.md) |
| D: Computation | Low-rank evaluation, streaming, accuracy and stability | [Performance](docs/PERFORMANCE.md) |

A/B use 32 initializations per condition and share the width-32, alpha=beta=0.35
condition. C uses 18 rates × 32 replicates, followed by 8 rates × 32 independent
validation replicates. Configurations, seeds, trajectories, failures, summaries
and environment information are saved with the results.

Reproduce the main studies in fresh output directories:

```bash
make experiment-ab GF_STUDY_DIR=results/reproduced_gradient_flow
make experiment-c SGD_PRIMARY_DIR=results/reproduced_fixed_budget
```

For a configurable gradient-flow example:

```bash
make experiment CONFIG=configs/phase1_beta_sweep.json WORKERS=1
```

Report-build instructions are in the
[workflow guide](docs/WORKFLOW_REFERENCE.md). See the
[validation record](docs/FINAL_VALIDATION.md) and
[submission checklist](docs/FINAL_SUBMISSION.md) for verified results and delivery details.
The source ZIP is a local snapshot without `.git`.

**AI assistance.** I used ChatGPT to support code development, computational
experiments, and report writing.
