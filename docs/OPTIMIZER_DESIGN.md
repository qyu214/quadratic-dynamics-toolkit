# Optimizer Explorer mathematical specification

This experiment uses the aligned Gaussian teacher, normalized over its nonzero rank r. For a fresh batch of n samples the scalar loss is the mean of (prediction − centered noisy teacher)²/2. The prediction is ‖Wᵀx‖²/m − b with m=rs. For residual q the gradients are g=(2/m) mean(q x xᵀW) and u=−mean(q). Both are evaluated at the same pre-update state. All scores use the existing exact noise-free population excess risk R and the existing rank-constrained floor F. The gap is R−F. See [the derivation](SGD_MODEL.md).

## Four matrix updates

Let W have p=d rows and q=rs columns. Every rule uses a matrix learning rate η in parameter-update units. Matrix decay λ is decoupled, W ← (1−ηλ)W − ηsD. For SGD and momentum s=1. Default decay is zero. Gradients, parameters, momentum and risk are float64.

| Rule | Direction D before shape scaling |
|---|---|
| SGD | Current batch gradient g. With η=h·rs, scalar rate h/δ and zero decay this reproduces PR #6 SGD. |
| Momentum SGD | Start v=0, update v←μv+g. Use v for classical momentum or g+μv for Nesterov, with zero dampening. |
| Exact polar | Start M=0, update M←μM+(1−μ)g. Set H=M, or H=(1−μ)g+μM with Nesterov. Compute D from the thin SVD of H as described below. |
| Polynomial Muon | Construct the same H. Compute D using the finite Newton–Schulz polynomial below. |

For both Muons the default multiplier is sqrt(max(1,p/q)), using W's stored orientation. Also support unit scaling and PyTorch's 0.2 sqrt(max(p,q)) RMS adjustment. The shape multiplier applies only to D. Keeping μ, Nesterov, η, λ, s and the bias rule fixed isolates the direction transform. Independently tuned comparisons also measure rate choice. The unnormalized momentum sum for Momentum SGD and EMA for Muon have different units.

For H=U diag(σ) Vᵀ, retain σ > max(p,q)·eps64·σmax. Define D=U_active V_activeᵀ, the canonical partial isometry with zero action on the nullspace. D is zero for the zero matrix. Full-rank tall D has orthonormal columns, full-rank wide D has orthonormal rows. For deficient rank these products are projectors. Extending the factor with extra unit singular values would require an arbitrary choice of nullspace bases.

For the PyTorch polynomial convention, transpose tall H before forming its smaller Gram matrix. Normalize by max(‖H‖F,1e−7). Each of five default iterations computes A=XXᵀ, B=−4.775 A+2.0315 A², X←3.4445 X+B X. Undo the transpose afterward. In exact arithmetic this composes x↦3.4445x−4.775x³+2.0315x⁵ on normalized singular values. Zeros stay zero, small positive values may stay small, and five iterations can give singular values above or below one. BF16 rounding can change numerical rank. Record precision whenever interpreting geometry.

## Reference and controlled arithmetic

The controlled NumPy implementation evaluates the PyTorch polynomial in float64 to isolate its finite-iteration effect from precision loss. A separate selectable CPU reference mode invokes the pinned PyTorch BF16 kernel. PyTorch casts H before normalization, clamps its Frobenius norm and uses two addmm operations per iteration. The PyTorch matrix defaults are η=.001, μ=.95, Nesterov on, λ=.1, five iterations, original shape scaling. Exact polar and controlled polynomial use the same float64 momentum input. Runtime depends on the numerical library and precision.

Keller Jordan uses the same coefficients and EMA/Nesterov construction. His code divides by norm+1e−7, performs separate BF16 operations, and uses η=.02 and zero matrix decay by default. The reference distinguishes matrix parameters from biases and provides auxiliary Adam for scalar parameters. PyTorch Muon itself accepts matrices only. Our reference configuration pairs the PyTorch matrix rule with an explicitly identified auxiliary scalar Adam rule; the controlled configurations use identical scalar SGD settings. The two published implementations can give different floating-point outputs. [PyTorch 2.10 implementation](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/optim/_muon.py) · [Keller Jordan implementation](https://github.com/KellerJordan/Muon/blob/f90a42b28e00b8d9d2d05865fe90d9f39abcbcbd/muon.py)

For controlled comparisons b←b−η_b u with a separately fixed bias rate. Optional auxiliary scalar Adam uses zero-initialized first and second moments, betas (.9,.95), bias correction from step 1, epsilon 1e−10 outside the square root, zero bias decay and a separate bias rate (reference preset .0003). All four algorithms receive gradients of the same scalar loss.

## Measurements and validation plan

The horizontal axes are optimizer updates k and fresh samples k·batch. Fixed-sample runs require exact divisibility. Elapsed time is observed wall time for each trajectory. Only the specified legacy SGD parameter mapping has a justified GF time kh. We assign no GF clock to momentum or Muon. Reuse PR #6 initialization and independent Gaussian data/noise streams, paired across methods within each replicate. A paired difference uses the two outcomes for the same replicate. Report sample SD/pointwise t intervals over independent replicates. Preserve partial observations and record failure step. Suppress complete-cohort statistics where a required replicate failed.

Check exact risk each update so crossing 10·max(1,R_initial) is observable even with sparse saved curves. A finite trajectory that crossed the threshold is classified as exploding finite. An overflow or nonfinite observation is classified as nonfinite, with the reason retained. SVD failure is a separate numerical failure. Bounded means only that the path stayed within the specified threshold during its measured window.

First validate individual updates, rank, polynomial singular values, replay and agreement with both the original SGD and a pinned torch.optim.Muon step. Benchmark short paths before tuning. Give each optimizer three candidate rates and four paired tuning replicates at d=32, β=.35. Freeze a rate per optimizer for eight fresh paired evaluation replicates at each d in {16,32,64} and β in {.1,.35,.6}, α=.7−β. Use r=d/2 and rs=d/4, batch 32 and 64 updates in the primary comparison. The two Muon transforms are also compared at identical matrix inputs with common scaling. Report the selected rates, sample and time budgets, failures and uncertainty.

With l=min(p,q) and L=max(p,q), batch gradients cost O(n·p·q) arithmetic, thin SVD O(L·l²), and the polynomial O(iterations·L·l²). The optimizer keeps W, up to one matrix momentum buffer, batch arrays and reduced factor/Gram temporaries. Scalar observations can grow with the output grid. The pure SGD/GF entry points retain their own original numerical conventions.
