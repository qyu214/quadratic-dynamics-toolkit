# Centering Mode in the Optimizer Explorer

The Explorer can now train the same optimizer on three quadratic models. The controlled comparison starts one trainable bias at the population mean of its initial prediction and keeps the original random-bias baseline as another condition. All conditions within a replicate share the initial weight matrix and the standardized training examples. The four optimizer implementations receive their matrix gradients through the same interface.

## Using the Explorer

Run **make ui**, choose **Optimizer Explorer → Compare centering modes**, select an optimizer and at least two conditions. Leave the optional learning-rate field empty for a single rate, or enter comma-separated matrix rates. The preview lists every requested condition before the run. The common model controls also support a single centering mode across a comparison of different optimizers.

Use **Trajectories** to compare total risk, feature risk or bias error. The signed error is $e=b-v(W)$ and the bias contribution to risk is $e^2/2$. For structural centering both equal zero by definition and the scalar-bias column is empty. A balanced trainable bias has zero initial error and then follows the selected scalar optimizer. The difference is visible in the bottom row of the curves below. **Stability** counts all bounded, exploding-but-finite, nonfinite and numerical-failure outcomes. **Learning-rate sensitivity** plots complete-cohort endpoint means against matrix rate and identifies rates with missing endpoints. Plot filters, downloads, and reopening a bundle read saved results.

In JSON, set the common mode on the model. A labelled condition can override it. Scalar optimizer settings apply to trainable conditions. Here is a minimal comparison of the three strategies with one optimizer:

~~~json
{
  "model": {"d": 16, "r": 8, "rs": 4, "centering_mode": "exact_centering", "replicates": 4},
  "budget": 128, "protocol": "samples", "save_every": 4,
  "optimizers": [
    {"label": "Exact", "algorithm": "sgd", "lr": 0.016, "batch_size": 1},
    {"label": "Oracle", "algorithm": "sgd", "lr": 0.016, "batch_size": 1,
     "centering_mode": "oracle_recentered"},
    {"label": "Balanced start", "algorithm": "sgd", "lr": 0.016, "batch_size": 1,
     "centering_mode": "trainable_bias", "bias_initialization": "balanced", "bias_lr": 0.02}
  ]
}
~~~

Omitting the new fields selects trainable bias and the existing model initialization, normally a standard normal draw. The original output columns retain their meanings. New bundles record the direct feature and bias risk components, effective centering and initialization, the matrix learning rate, and a hash of the weights alone so that paired initialization can be checked when scalar states differ. Older bundles can be reopened with their originally recorded metrics. [Model strategy](../src/model_centering.py) · [Backend and saved format](../src/optimizer_experiments.py)

## Why exact centering and oracle recentering can behave differently

Both models predict $x^\top WW^\top x/m-\operatorname{tr}(\Sigma WW^\top)/m$ with $m=r_s$. For a centered residual $q=f_W(x)-y$, the exact sample gradient is $(2/m)q(xx^\top-\Sigma)W$. The oracle holds the trace fixed while differentiating and supplies $(2/m)qxx^\top W$. Since $\mathbb E[q\mid W]=0$, the two estimators have the same conditional mean. The joint model uses its actual trainable residual and its original scalar SGD or Adam step.

The distinction is especially visible with a single example. The oracle matrix gradient has rank at most one. If $W$ has full column rank, $\Sigma$ is positive definite and $q\ne0$, the exact gradient has the rank of $W$ almost surely: writing $x=\Sigma^{1/2}z$, the middle factor $zz^\top-I$ is invertible except when $\|z\|^2=1$. A polar transform responds directly to this change in rank and singular directions. Momentum and nonlinear matrix transforms act on the supplied gradient, so equality of population gradients alone does not imply equal optimizer trajectories. [Mathematical specification](OPTIMIZER_CENTERING_DESIGN.md) · [Centered objective and noise identities](CENTERED_SGD_MATH.md)

## Checkpoint before the four-optimizer run

The checkpoint used 32 online SGD paths at $d=16$, rank eight and width four, with 128 fresh samples per path. It crossed four paired seeds, two rates and four conditions. The trainable scalar used the earlier two-timescale convention. The 24 paths with a historical counterpart reproduced all 3,096 corresponding total risks, feature risks and signed bias mismatches exactly. All 32 finished bounded. The balanced trainable condition shared the same $W_0$ and sample streams, and started at zero mismatch. The checkpoint ran in 0.72 seconds on the recorded machine. [Checkpoint validation](../results/optimizer_centering_study/checkpoint_validation.json) · [Original inputs](../results/optimizer_centering_study/sgd_checkpoint/config.json)

## Four optimizers under matched centering strategies

The subsequent study used fresh seeds, unit isotropic covariance, zero observation noise and the same 128-sample online budget. We crossed four methods, four centering/initialization choices, three matrix rates per method and eight paired replicates, yielding 384 trajectories. Trainable conditions used scalar SGD at 0.02 across the grid. Both Muons used the same momentum and shape scaling, float64 precision, and zero weight decay. The matrix rates have optimizer-specific units. The middle rate for each method was identified before the run. [Prespecified settings](OPTIMIZER_CENTERING_DESIGN.md) · [Resolved experiment](../results/optimizer_centering_study/four_optimizer_comparison/resolved_config.json)

| Optimizer | Middle matrix rate | Trainable, random | Trainable, balanced | Exact centering | Oracle recentered |
|---|---:|---:|---:|---:|---:|
| SGD | 0.016 | 0.770 | 0.745 | 0.739 | 0.750 |
| Momentum SGD | 0.004 | 0.707 | 1.183 | 0.782 | 1.792 |
| Exact polar | 0.032 | 1.069 | 1.156 | 1.413 | 2.300 |
| Polynomial Muon | 0.032 | 0.943 | 0.990 | 1.138 | 2.770 |

Entries are **mean terminal feature risk** on the same eight initializations and data streams. At the SGD middle rate, learned bias error contributed another 0.0187 with random initialization and 0.0166 with balanced initialization. Exact and oracle centering contributed zero throughout. The paired oracle-minus-exact feature difference for SGD was 0.0110 with a pointwise 95% interval of [−0.0010, 0.0230]. For polynomial Muon it was 1.632 [−1.019, 4.283]. All four middle-rate oracle-versus-exact intervals include zero. Eight seeds and three rates at one model provide little basis for a general ranking. [Per-condition estimates](../results/optimizer_centering_study/condition_scores.csv) · [Paired contrasts](../results/optimizer_centering_study/four_optimizer_comparison/paired_endpoints.csv)

![Total risk, feature risk and bias error at the middle matrix rate for each optimizer](../results/optimizer_centering_study/centering_curves.png)

Of the 384 runs, 287 stayed bounded, 65 finished with a finite excursion, and 32 became nonfinite. Every momentum-SGD trajectory at 0.016 became nonfinite, across all four centering choices. All 64 trajectories across both Muon variants at 0.128 finished finite after a large excursion. One additional polynomial-Muon oracle run exceeded the threshold at 0.032. The threshold is peak total risk above $10\max(1,R_0)$, evaluated at **every** step even though the comparison saved every eighth step. The cutoff consequently depends on the initial joint bias. A bounded outcome alone does not imply risk reduction. Finite excursions are included in endpoint means. A failed replicate suppresses the corresponding cohort mean and remains in stability counts. [Per-path statuses and failure steps](../results/optimizer_centering_study/four_optimizer_comparison/runs.csv)

![Learning-rate sensitivity of endpoint feature risk and fraction of bounded finite runs](../results/optimizer_centering_study/centering_sensitivity.png)

## Reproduction and checks

The checked-in runs appear in **Open an optimizer run** under **optimizer_centering_study**. The CLI can also replay either resolved configuration. To reproduce the staged study in a fresh directory:

~~~bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.optimizer_centering_study checkpoint --root results/my-centering-study
python -m scripts.optimizer_centering_study compare --root results/my-centering-study
python -m scripts.optimizer_centering_study analyze --root results/my-centering-study
python -m scripts.optimizer_centering_study replay --root results/my-centering-study
make test
~~~

The baseline suite passed 506 tests and the extended suite passed 549. New tests exercise the derivatives delivered to each optimizer, including the frozen-trace oracle derivative, and integrate Gaussian samples and independent observation noise by quadrature to check the relevant population objectives and gradient expectations. Direct evaluations against dense residuals check the risk decomposition, including a large-bias case in which subtracting the bias term from total risk loses the feature signal. Scalar-free steps preserve matrix arithmetic, buffers and shape scaling, including the optional pinned PyTorch BF16 configuration. [Gradient and objective tests](../tests/test_explorer_gradient_strategies.py) · [Risk, pairing and replay tests](../tests/test_explorer_model_centering.py) · [Matrix-only tests](../tests/test_optimizer_matrix_only.py)

Replaying both new resolved configurations reproduced every recorded scientific field in the trajectories, run records, summary tables and paired endpoint contrasts. Measured wall times are excluded. Replaying the pre-centering four-optimizer bundle also reproduced all 544 original observations across 32 paths. Additional regression checks matched the earlier pinned BF16 bundle and all 139,432 finite observations in the earlier three-model SGD pilot. Streamlit tests opened historical and new bundles, changed model and plot controls, displayed failure cases, and downloaded results without triggering a simulation. The local Streamlit health endpoint and app entry page also responded successfully. [Replay counts](../results/optimizer_centering_study/replay_validation.json) · [UI integration tests](../tests/test_explorer_centering_ui.py)
