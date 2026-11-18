# A matched population GF reference in the Optimizer Explorer

The overlay answers a specific question. Starting at this replicate's weights, how does the exact population risk evolve under the model's deterministic gradient flow? The reference uses the same diagonal covariance, normalized teacher, teacher rank, student width, risk evaluator and initial state as the optimizer. A GF path has no sample or observation-noise draws. Across replicates its uncertainty comes from initialization.

## Vector fields and time

Write $m=r_s$, $G=WW^\top/m$, $H$ for the normalized teacher, $v=\mathrm{tr}(\Sigma G)$, and $e=b-v$. The Gaussian population feature risk is $F=\|\Sigma^{1/2}(G-H)\Sigma^{1/2}\|_F^2$ and the trainable model has $R=F+e^2/2$. These are excess risks with the irreducible observation noise removed. Define $A=\Sigma(G-H)\Sigma$.

| Model | Population field in toolkit GF time |
|---|---|
| Trainable Bias | $\dot W=-m\nabla_W R=-4AW+2e\Sigma W$, $\dot b=-s e$ |
| Exact Centering and Oracle Recentered | $\dot W=-m\nabla F=-4AW$, with zero mismatch throughout |

Trainable Bias starts at the same normal, zero or population-balanced $b_0$ as its optimizer. When started balanced, $v(W)$ can change immediately, and the joint field continues to evolve its scalar. For the two structurally centered models the centered residual has zero population mean. Thus the difference between their sample matrix estimators, proportional to that residual times $\Sigma W$, has zero conditional expectation. Their GF path is identical for a given $W_0$ even when their stochastic paths separate. [Centering derivation](OPTIMIZER_CENTERING_DESIGN.md)

The Explorer's ordinary SGD takes a raw matrix step $-\eta g_W$ and a scalar SGD step $-\gamma g_b$. The stochastic gradients are averages over the batch. Matching their expected increments to one Euler step of the displayed joint field gives

$$
\Delta t=\eta/m,\qquad t_k=k\eta/m,\qquad s=1/\delta_{\rm GF}=m\gamma/\eta .
$$

Indeed $\Delta t\,\dot W=-\eta\nabla_W R$ and $\Delta t\,\dot b=-\gamma e$. A positive matrix rate and zero scalar rate give a frozen scalar ($s=0$). To target a specific joint GF timescale $\delta$, set the Explorer scalar learning rate to $\eta/(m\delta)$. In the original mini-batch SGD driver the parameter called `learning_rate` is already $h=\eta/m$ and the scalar step is $h/\delta$. An axis in samples uses $k=\text{samples}/\text{batch size}$, including when different optimizers use different batch sizes. This time conversion is exact for matching local mean drift. A finite stochastic trajectory can depart from the ODE.

Momentum, exact-polar Muon and polynomial Muon use an independently selected GF horizon. The same reference-only treatment applies to matrix weight decay, a zero matrix rate, and joint SGD with scalar Adam. Structural centering ignores the scalar settings. For the independent joint reference choose $\delta$ directly. Its time axis carries no conversion to optimizer steps, samples or runtime. The plotted rank floor comes from the common model for both curves. The gap subtracts this floor from total population risk.

## Running and reopening a comparison

```bash
make ui
# Or run the same Explorer backend without Streamlit
python -m src.optimizer_experiments configs/optimizer_gf_reference.json
```

In **Optimizer Explorer**, enable the population GF reference before pressing **Run optimizer experiment**. In the trajectories view choose a risk quantity. Use the step or sample axis for optimizer work. The independently timed population references have their own panel in the same figure. Display settings, downloads and reopening a saved run operate on the saved numbers.

The optional JSON object `gf_reference` accepts the following settings.

| Field | Default | Meaning |
|---|---:|---|
| `enabled` | `false` | Compute and save references during the optimizer run |
| `time_max`, `points` | `1.0`, `41` | End time and number of evenly spaced points including zero for independently timed references |
| `delta` | `0.05` | Joint bias timescale for independently timed references |
| `rtol`, `atol` | `1e-8`, `1e-10` | Relative and absolute tolerances for RK45 |
| `max_internal_steps` | `100000` | Maximum accepted solver steps per shared reference solve |

SGD-aligned output uses the optimizer's planned save steps, including the endpoint. The extra CSVs contain the individual paths (`gf_trajectories.csv`), pointwise summaries (`gf_summary.csv`) and pairing information and solve status (`gf_runs.csv`). Pointwise 95% Student $t$ intervals describe variability over matched independent initializations. They require at least two replicates and are reported for complete cohorts. They are intervals for each curve's mean, so overlapping bands do not test a paired difference. The optional reference paths can finish even when a stochastic path fails. If a GF integration stops early, the bundle records the reason and retains its completed observations. Check `saved_points`, `planned_points` and the per-time cohort counts when a curve or interval is missing.

To replay a run, pass its saved `resolved_config.json` to `python -m src.optimizer_experiments` and specify a fresh `--output` directory. Earlier runs that omitted the reference still open in the Explorer.

## Numerical and UI validation

The example uses $d=16$, teacher rank 8, width 4, $(\alpha,\beta)=(0.1,0.6)$, four independent initializations and 256 samples per condition. The three SGD conditions use batch size 8 and $\eta=0.02$, so 32 updates end at $t=0.16$. The trainable SGD condition uses $\gamma=0.05$, giving $s=10$. The Momentum and Muon conditions use a population reference up to $t=0.4$; its joint flow uses $s=20$. The rank floor is 0.1499470302485066. [Example configuration](../configs/optimizer_gf_reference.json) · [Saved run](../results/optimizer_gf_reference/demo)

![Population excess risk on the sample axis above and the independent GF-time axis below](../results/optimizer_gf_reference/population_risk.png)

All 24 pairs had identical optimizer/GF initial-state fingerprints and initial risks. Matching used 12 distinct solves, since the structurally centered arms shared four weight-only paths. A separate check integrated the dense population gradients with DOP853 at `rtol=1e-12`, `atol=1e-14` and compared all 456 saved GF observations. Maximum absolute discrepancies at the Explorer's default tolerances were as follows.

| Quantity | Maximum absolute difference |
|---|---:|
| Population risk | $4.34\times10^{-8}$ or less |
| Feature risk | $3.11\times10^{-8}$ or less |
| Signed bias mismatch | $2.73\times10^{-8}$ or less |
| Risk minus floor | $4.34\times10^{-8}$ or less |

All three GF CSVs replayed byte for byte from the resolved configuration. Running the identical stochastic experiment on the parent centering branch reproduced all 408 optimizer observations, 24 run records, 102 summary rows and 90 paired non-timing contrasts after excluding wall-clock measurements.

The regression suite passed all 593 tests, including 44 added for this extension. Gaussian quadrature checks every component of the expected SGD increment against the field supplied to the solver. Closed-form tests cover an active teacher mode, a teacher-null mode, pure scalar relaxation and a frozen scalar. A capped-solve test retains a completed short path and the valid prefix of its longer shared path. Streamlit tests count optimizer and GF calls while switching quantities, axes, intervals and overlay visibility, downloading and reopening. The UI tests also exercise mixed-clock figures and the shared centered path at different batch sizes.

```bash
make test
# Focused overlay regression tests
python -m pytest -q tests/test_optimizer_gf*.py
```
