# Optimizer Explorer pilot

Eight fresh paired replicates per condition compared SGD, Nesterov momentum SGD, exact-polar Muon and five-step polynomial Muon at d = 16, 32 and 64. The two Muon variants selected the same matrix learning rate. Their held-out comparisons therefore isolate the matrix transform, with identical initialization, samples, buffer convention, scalar bias rule and shape multiplier. The first-step matrix directions differed by 8.8–25.3% in relative Frobenius norm. The population-risk differences at 64 updates were much smaller and changed sign across settings.

## Design and selection

The aligned model uses r=d/2, rs=d/4, α=0.7−β, β∈{0.1, 0.35, 0.6}, paper weight initialization, normal bias and noiseless Gaussian observations. At a fixed d, each replicate shares its initial weights and bias across β. The underlying standard normals match across β, with each covariance applied to those draws. All optimizers within a condition see identical mini-batches. Trial records store the initialization hash and both data stream seeds.

The matrix learning rate η multiplies the gradient direction in parameter units. The controlled bias update uses plain SGD with scalar rate 0.02 for every method and candidate. Weight decay is zero. Momentum uses μ=0.9 and Nesterov in all three momentum-based methods. Both Muons use the original shape factor, equal to two for these dimensions. The traditional momentum buffer and Muon EMA have different conventions. The primary grid uses float64, including the polynomial. A separate paired subset runs the PyTorch BF16 matrix kernel. The mathematical specification gives the exact rules. [Optimizer design](OPTIMIZER_DESIGN.md)

Four tuning replicates at d=32, β=0.35 scored three candidate rates per method at a common 64 updates and batch size 32. Selection minimizes mean exact risk minus floor among candidates with four bounded finite outcomes. Ties favor the smaller rate. If a method has no eligible candidate, the script preserves the tuning evidence and raises an error before evaluation. All 48 tuning outcomes met the criterion.

| Matrix update | Candidate rates | Tuning mean gap in candidate order | Selected η |
|---|---|---|---:|
| SGD | .032, .128, .512 | .7890, .6156, .5100 | .512 |
| Nesterov momentum | .004, .016, .064 | .7871, .6163, .5152 | .064 |
| Exact polar | .008, .032, .128 | .6516, .5126, .6043 | .032 |
| Polynomial Muon | .008, .032, .128 | .6704, .5153, .5962 | .032 |

These absolute rates were chosen for this pilot. SGD and momentum selected the upper ends of their grids, so their rate optima remain unresolved. The four selected rates were frozen before evaluation across all nine models. Timing, tuning and held-out runs use distinct initialization/data master seed pairs. Held-out replicate IDs 0–7 correspond to independent initializations and data streams within each condition. The same IDs across optimizer settings pair observations for comparisons. [Design and seeds](../results/optimizer_pilot/design.json) · [Tuning scores](../results/optimizer_pilot/tuning_scores.csv)

## Population risk and representational gap

The exact floor is common to all three β values at fixed d because the squared covariance-weighted teacher spectrum is proportional to i⁻¹·⁴ up to rank r. Summing its normalized tail beyond rs gives floors 0.149947, 0.107918 and 0.077850 for d=16, 32 and 64. Adding the corresponding floor to any reported gap recovers population excess risk. Each primary trajectory processes 2,048 samples over 64 updates. Results use optimizer steps and samples as the comparison axes.

| d | β | Mean SGD gap | Mean momentum gap | Mean exact-polar gap | Mean polynomial gap |
|---:|---:|---:|---:|---:|---:|
| 16 | .10 | .40251 | .34470 | .33231 | .33175 |
| 16 | .35 | .35125 | .32781 | .32817 | .32672 |
| 16 | .60 | .33806 | .32061 | .32229 | .32157 |
| 32 | .10 | .30934 | .31599 | .32472 | .32296 |
| 32 | .35 | .30459 | .31429 | .30884 | .30741 |
| 32 | .60 | .31371 | .32224 | .30109 | .30216 |
| 64 | .10 | .53101 | .53019 | .50897 | .51269 |
| 64 | .35 | .52262 | .52588 | .47547 | .47948 |
| 64 | .60 | .52397 | .52569 | .46102 | .46666 |

At d=32, β=.35 the mean population risks for SGD, momentum, exact polar and polynomial were .41250, .42220, .41676 and .41533. Their signed bias mismatches averaged −.2634, −.2683, −.2858 and −.2840. The complete tables include pointwise 95% Student-t intervals across independent replicates. For example, the exact-polar gap minus SGD gap was .00426 [−.00930, .01781] in this condition. At d=64, β=.6 the polynomial gap minus exact-polar gap was .00564 [.00233, .00894], compared with −.00143 [−.00277, −.00010] at d=32, β=.35. These estimates use within-replicate differences. The many settings and small number of seeds limit inference about an ordering across optimizers. [Endpoint means and paired comparisons to SGD](../results/optimizer_pilot/heldout_summary.csv) · [All optimizer pairs in the d=32, β=.35 case](../results/optimizer_pilot/heldout_d32_beta0.35/paired_endpoints.csv)

![Held-out mean gap and pointwise uncertainty across all nine models](../results/optimizer_pilot/heldout_curves.png)

## Equal sample budget with unequal update counts

At d=32, β=.35 we also used batch 128 with the same frozen settings and 2,048 samples. Batch 32 permits 64 updates and batch 128 permits 16. The two sizes divide the same seeded Gaussian sample stream into different updates. Holding the pair of seeds fixed preserves pairing. Both the batch noise and the number of available updates change, so this comparison measures their combined effect.

| Optimizer | Gap, B=32 | Gap, B=128 | Paired increase [95% t interval] |
|---|---:|---:|---:|
| SGD | .3046 | .5206 | .2161 [.0965, .3356] |
| Momentum | .3143 | .6047 | .2904 [.1950, .3858] |
| Exact polar | .3088 | .5846 | .2757 [.1675, .3839] |
| Polynomial | .3074 | .5935 | .2861 [.1808, .3915] |

The larger batch finished at higher risk for all four methods on this pilot. The learning rates were tuned at batch 32, which limits interpretation of differences at batch 128. The batch-32 observations come from the primary grid and contribute eight unique held-out trials per method. [Paired sample-budget results](../results/optimizer_pilot/batch_budget_pairs.csv)

## Direction geometry and precision

For each of the 72 held-out model/replicate pairs, the same initial weights and first batch determine the matrix gradient g. With a zero EMA buffer and Nesterov enabled, the first Muon transform input is H=(1−μ²)g. We compare the canonical SVD partial isometry P with the five-iteration polynomial output Q on that same H. Common η and shape scaling cancel in the norm ratios. Across these matched matrices, ‖Q−P‖F/‖P‖F ranged from .0876 to .2529, ‖Q‖F/‖P‖F from .814 to 1.068, and the Frobenius cosine from .9773 to .9986. The singular values of Q spanned .6818 to 1.1343. All inputs had full column rank at these first updates. Rank-deficient inputs are covered by the mathematical tests. The geometry measurement applies to the initial update. Later, the paths visit different model states. [Per-input geometry](../results/optimizer_pilot/update_geometry.csv)

We reran the eight d=32, β=.35 polynomial trajectories using the pinned PyTorch 2.10.0 CPU BF16 kernel, with the controlled bias SGD setting and selected matrix rate unchanged. BF16 minus float64 mean endpoint gap was −.0000226 with a paired 95% interval [−.0001242, .0000789]. Individual differences ranged from −.000243 to .000161. Mean trajectory times were 5.245 ms in the BF16 mode and 3.921 ms in float64. This measures the CPU path in the toolkit including NumPy/PyTorch conversions. Hardware, dtype and arithmetic choices matter for any extrapolation. [Precision comparison](../results/optimizer_pilot/precision_pairs.csv)

## Runtime, stability and coverage

We first timed three 16-update paths per algorithm at each dimension in ascending order. The recorded median times projected 0.911 seconds in the 288 main trajectory loops. Those loops took 0.910 seconds in total. The complete pilot took 3.47 seconds within the driver, including summaries and figures. Fresh interpreter startup is outside that timing. Runs used one thread for BLAS and OpenMP. Each trajectory timer includes Gaussian sampling, updates and exact risk evaluation at every update. Setup and CSV/plotting work are outside those per-trajectory timers. Absolute cost differences are small, and the fixed execution order may affect timing. [Timing trials](../results/optimizer_pilot/timing.csv) · [Pilot wall time and run counts](../results/optimizer_pilot/pilot_metadata.json)

| d | SGD ms | Momentum ms | Exact polar ms | Polynomial ms |
|---:|---:|---:|---:|---:|
| 16 | 1.68 | 1.71 | 2.46 | 2.83 |
| 32 | 2.35 | 2.43 | 3.72 | 3.97 |
| 64 | 2.77 | 2.85 | 5.64 | 5.50 |

The table averages the 64-update trajectories across the three β values and eight evaluation replicates. At d=16 and d=32 SVD was faster than five polynomial iterations on this machine. At d=64 their mean times were close. Matrix transform overhead, sampling and the exact risk checks all contribute. With l=min(d,rs) and L=max(d,rs), dense thin SVD costs O(Ll²); k steps of the reduced Gram polynomial cost O(kLl²). Kernel throughput, allocation and memory layout can dominate at these sizes. [Runtime and geometry figure](../results/optimizer_pilot/cost_geometry.png)

There were 412 trajectories in total, comprising 36 timing, 48 tuning, 288 main evaluation, 32 additional sample-budget and eight BF16 trials. All remained finite. Each stayed below the peak-risk threshold of 10 times max(1,initial risk) when checked after every update. Counts use the full planned denominators. A condition with zero failures in eight independent trials still has a two-sided 95% Wilson upper bound of about 32%. Failure handling, including a finite path that exceeds the threshold and nonfinite failures, has separate deterministic regression tests. The data cover fresh noiseless Gaussian batches, one rank/width ratio, one initialization scale and short horizons through 64 updates. An asymptotic rate or universal optimizer ranking cannot be estimated from this design.

## Reproduce

From the experimental branch with base requirements and the optional pinned PyTorch dependency installed, choose a new output directory.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m scripts.optimizer_pilot --include-bf16 --output results/my-optimizer-pilot
```

Omitting `--include-bf16` runs the portable float64 study. The driver writes its plan before timing or tuning, then records the selected rates before testing. Each subexperiment saves a resolved configuration, raw trajectory CSV, per-replicate outcomes, pointwise summaries, paired endpoints, and source/environment metadata. The numerical run used clean source commit `1a3cac7`. Replaying a config reproduces the numerical paths in the recorded environment. Wall-clock measurements vary. [Pilot source](../scripts/optimizer_pilot.py) · [Example resolved configuration](../results/optimizer_pilot/heldout_d32_beta0.35/resolved_config.json)
