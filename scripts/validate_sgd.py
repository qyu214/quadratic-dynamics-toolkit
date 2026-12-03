"""Small reproducible research checks for the experimental SGD extension.

Run via make validate-sgd to fix BLAS thread counts before Python imports.
No fitted theoretical scaling law or claim of large-scale paper reproduction.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.experiments import _code_version, _save_json
from src.methods import population_risk_and_gradients
from src.methods_optimized import low_rank_field, solve_paper_population_gf_optimized
from src.risk import population_risk
from src.sgd import SGDConfig, SGDStabilityError, batch_loss_and_gradients, sample_batch, solve_minibatch_sgd
from src.sgd_experiments import (SGDExperimentConfig, initial_state, paired_errors,
                                 run_sgd_experiment, simulate_sgd_experiment)


def read_frame(path):
    # Inspect the full small table: GF rows have blank SGD-specific fields.
    sample = pd.read_csv(path)
    converters = {k: lambda s: float(s) if s else np.nan for k in sample.select_dtypes("float").columns}
    return pd.read_csv(path, converters=converters)


def gradient_checks(output):
    rows = []
    for d in (16, 32, 64):
        for r in (d//2, d):
            cfg = SimulationConfig(d=d, r=r, rs=d//4, seed=20261118)
            W, b, _ = initial_state(cfg, 0)
            lam, B = make_diagonal_spectrum(d, cfg.beta, cfg.alpha, r)
            risk, gw, gb, _ = population_risk_and_gradients(W, b, lam, np.diag(B))
            for sigma in (0., .5):
                rng_x, rng_n = np.random.default_rng(450+d), np.random.default_rng(550+d)
                blocks = []
                for _ in range(256):
                    X, y = sample_batch(rng_x, rng_n, 512, lam, B, sigma)
                    loss, gW, gB = batch_loss_and_gradients(W, b, X, y)
                    blocks.append(np.r_[loss, gW.ravel(), gB])
                blocks = np.array(blocks)
                truth = np.r_[risk + sigma**2/2, gw.ravel(), gb]
                difference = blocks.mean(axis=0) - truth
                se = blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))
                z = np.abs(difference) / se
                rows.append(dict(d=d, r=r, rs=cfg.rs, noise_std=sigma, blocks=len(blocks),
                                 batch_size=512, samples=512*len(blocks),
                                 relative_weight_gradient_error=float(np.linalg.norm(difference[1:-1])/np.linalg.norm(gw)),
                                 weight_gradient_max_abs_z=float(z[1:-1].max()), bias_abs_z=float(z[-1]),
                                 loss_abs_z=float(z[0]), max_abs_z=float(z.max())))
    table = pd.DataFrame(rows)
    table.to_csv(output / "gradient_unbiasedness.csv", index=False)
    # Broad MC screen complements the exact deterministic quadrature tests.
    assert table.max_abs_z.max() < 6, "Gradient MC discrepancy exceeds six estimated standard errors"
    return table


def error_summary(paired):
    rows = []
    for (label, h, batch, sigma, rep), g in paired.groupby(
            ["label", "learning_rate", "batch_size", "noise_std", "replicate"], sort=False):
        end = g.sort_values("time").iloc[-1]
        rows.append(dict(label=label, learning_rate=h, batch_size=batch, noise_std=sigma, replicate=rep,
                         risk_rmse=float(np.sqrt(np.mean(g.risk_error**2))),
                         bias_rmse=float(np.sqrt(np.mean(g.bias_error**2))),
                         endpoint_risk_error=float(end.risk_error), endpoint_bias_error=float(end.bias_error)))
    per_rep = pd.DataFrame(rows)
    result = per_rep.groupby(["label", "learning_rate", "batch_size", "noise_std"], sort=False).agg(
        mean_risk_rmse=("risk_rmse", "mean"), sd_risk_rmse=("risk_rmse", "std"),
        mean_bias_rmse=("bias_rmse", "mean"), sd_bias_rmse=("bias_rmse", "std"),
        mean_endpoint_risk_error=("endpoint_risk_error", "mean"),
        mean_endpoint_bias_error=("endpoint_bias_error", "mean"), n=("replicate", "size")).reset_index()
    result["mcse_risk_rmse"] = result.sd_risk_rmse / np.sqrt(result.n)
    result["mcse_bias_rmse"] = result.sd_bias_rmse / np.sqrt(result.n)
    return per_rep, result


def reference_and_euler(experiment, raw, output):
    cfg = experiment.model
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    reference_rows, euler_rows = [], []
    for rep in range(cfg.replicates):
        W0, b0, _ = initial_state(cfg, rep)
        gf = raw[(raw.algorithm == "GF") & (raw.replicate == rep)].sort_values("time")
        times = gf.time.to_numpy()
        for rtol, atol, tag in ((1e-11, 1e-13, "tight RK45"), (1e-8, 1e-10, "default RK45")):
            _, risks, biases = solve_paper_population_gf_optimized(
                W0, b0, lam, B, times, method="RK45", delta=cfg.delta, rtol=rtol, atol=atol)
            reference_rows.append(dict(replicate=rep, comparison=tag,
                                       maximum_risk_difference=float(np.max(np.abs(risks-gf.population_risk))),
                                       maximum_bias_difference=float(np.max(np.abs(biases-gf.bias_mismatch)))))
        if rep >= 3:
            continue
        # Deterministic population Euler separates time discretization from sampling.
        for condition in experiment.conditions:
            scfg = condition.config
            W, b = W0.copy(), b0
            saved = set(scfg.saved_steps())
            for step in range(scfg.steps + 1):
                if step in saved:
                    risk, bias = population_risk(W, b, lam, B, evaluator="dense")
                    euler_rows.append(dict(label=condition.label, replicate=rep, time=step*scfg.learning_rate,
                                           learning_rate=scfg.learning_rate, batch_size=scfg.batch_size,
                                           noise_std=0., population_risk=risk, bias_mismatch=bias))
                if step < scfg.steps:
                    field, e = low_rank_field(W, b, lam, lam**2*B)
                    W += scfg.learning_rate * field
                    b -= scfg.learning_rate/cfg.delta * e
    references = pd.DataFrame(reference_rows)
    references.to_csv(output / "gf_reference_crosscheck.csv", index=False)
    tight = references[references.comparison == "tight RK45"]
    assert tight.maximum_risk_difference.max() < 1e-9 and tight.maximum_bias_difference.max() < 1e-9
    euler = pd.DataFrame(euler_rows).merge(
        raw[raw.algorithm == "GF"][["replicate", "time", "population_risk", "bias_mismatch"]],
        on=["replicate", "time"], suffixes=("", "_gf"), validate="many_to_one")
    euler["risk_error"] = euler.population_risk - euler.population_risk_gf
    euler["bias_error"] = euler.bias_mismatch - euler.bias_mismatch_gf
    euler.to_csv(output / "population_euler_trajectories.csv", index=False)
    _, summary = error_summary(euler)
    summary.to_csv(output / "population_euler_errors.csv", index=False)
    return references, summary


def stability_checks(output):
    cfg = SimulationConfig(d=16, r=8, rs=4, seed=20261118)
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    records = []
    for h in (.001, .01, .05, .1, .2):
        for batch in (1, 32, 128):
            scfg = SGDConfig(learning_rate=h, steps=round(2/h), batch_size=batch,
                             save_every=max(1, round(.04/h)))
            for rep in range(4):
                W, b, _ = initial_state(cfg, rep)
                row = dict(learning_rate=h, batch_size=batch, replicate=rep, steps=scfg.steps,
                           initial_risk=population_risk(W, b, lam, B)[0], bias_only_bound_exceeded=h >= 2*cfg.delta)
                with warnings.catch_warnings(record=True):
                    try:
                        result = solve_minibatch_sgd(W, b, lam, B, scfg, replicate=rep, delta=cfg.delta)
                        row.update(status="finite", final_risk=float(result.risks[-1]),
                                   maximum_saved_risk=float(result.risks.max()), failure_step=None, error=None)
                    except SGDStabilityError as exc:
                        row.update(status="failed", final_risk=None, maximum_saved_risk=None,
                                   failure_step=exc.step, error=str(exc))
                records.append(row)
    table = pd.DataFrame(records)
    table.to_csv(output / "stability_runs.csv", index=False)
    summary = table.assign(failed=table.status == "failed").groupby(["learning_rate", "batch_size"], as_index=False).agg(
        failures=("failed", "sum"), runs=("replicate", "size"),
        max_finite_saved_risk=("maximum_saved_risk", "max"))
    summary.to_csv(output / "stability_summary.csv", index=False)
    return summary


def save_figure(figure, output, name):
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"{name}.{suffix}", dpi=180)
    figure.clear()


def figures(output, learning, euler, batches, stability):
    fig = Figure(figsize=(10.5, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for ax, metric in zip(axes, ("risk", "bias")):
        ax.errorbar(learning.learning_rate, learning[f"mean_{metric}_rmse"],
                    yerr=learning[f"mcse_{metric}_rmse"], fmt="o-", label="SGD, batch 128 (16 replicates)")
        ax.plot(euler.learning_rate, euler[f"mean_{metric}_rmse"], "s--", label="Population Euler (3 replicates)")
        ax.set(xscale="log", yscale="log", xlabel="GF time increment h",
               ylabel=f"Mean trajectory {metric} RMSE vs tight GF")
        ticks = sorted(learning.learning_rate)
        ax.set_xticks(ticks, [f"{h:g}" for h in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Learning-rate check · d=16, r=8, rs=4, T=1\nError bars: one Monte Carlo standard error; no fitted scaling law")
    save_figure(fig, output, "learning_rate_convergence")
    fig = Figure(figsize=(10.5, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for sigma, group in batches.groupby("noise_std"):
        group = group.sort_values("batch_size")
        for ax, metric in zip(axes, ("risk", "bias")):
            ax.errorbar(group.batch_size, group[f"mean_{metric}_rmse"],
                        yerr=group[f"mcse_{metric}_rmse"], fmt="o-", label=f"noise std = {sigma:g}")
            ax.set(xscale="log", yscale="log", xlabel="Mini-batch size",
                   ylabel=f"Mean trajectory {metric} RMSE vs tight GF")
            ax.set_xticks(group.batch_size, [f"{int(n)}" for n in group.batch_size])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=.2)
    for ax in axes:
        ax.legend()
    fig.suptitle("Batch size / observation noise · d=32, r=16, rs=8, h=0.001, T=2\n8 paired replicates; error bars: one Monte Carlo standard error")
    save_figure(fig, output, "batch_noise_comparison")
    matrix = stability.pivot(index="batch_size", columns="learning_rate", values="failures")
    fig = Figure(figsize=(8, 3.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.imshow(matrix.to_numpy(), vmin=0, vmax=4, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), [f"{v:g}" for v in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), [str(v) for v in matrix.index])
    for row in range(len(matrix)):
        for col in range(len(matrix.columns)):
            ax.text(col, row, f"{matrix.iloc[row,col]}/4", ha="center", va="center",
                    color="white" if matrix.iloc[row,col] >= 3 else "black")
    ax.set(xlabel="GF time increment h", ylabel="Batch size", title="Detected nonfinite runs · d=16, T=2, no noise\nFinite does not imply accurate or stable for longer times")
    save_figure(fig, output, "stability_failures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    source = _code_version()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    protocol = dict(source=source, gradient_blocks=256, gradient_batch_size=512,
                    initialization_seed=20261118, batch_seed=90210, delta=.05,
                    learning_rate_replicates=16, noise_batch_replicates=8,
                    dimension_replicates=4, stability_replicates=4,
                    gf_reference="DOP853 rtol=1e-11 atol=1e-13, crosschecked with RK45",
                    uncertainty="empirical error bars are one MCSE across independent replicates")
    _save_json(output / "protocol.json", protocol)
    gradients = gradient_checks(output)
    print(f"Gradient checks: max |z|={gradients.max_abs_z.max():.3f}", flush=True)
    learning_spec = dict(study_id="sgd_learning_rate", model=dict(
        d=16, r=8, rs=4, seed=20261118, replicates=16, method="DOP853", rtol=1e-11, atol=1e-13),
        sgd=[dict(label=f"SGD h={h:g}", learning_rate=h, batch_size=128,
                  steps=round(1/h), save_every=round(.04/h)) for h in (.004, .002, .001, .0005, .00025)])
    run_sgd_experiment(learning_spec, output / "learning-rate")
    learning_raw = read_frame(output / "learning-rate/trajectories.csv")
    reps, learning = error_summary(paired_errors(learning_raw))
    reps.to_csv(output / "learning_rate_replicate_errors.csv", index=False)
    learning.to_csv(output / "learning_rate_errors.csv", index=False)
    experiment = SGDExperimentConfig.from_dict(learning_spec)
    references, euler = reference_and_euler(experiment, learning_raw, output)
    print("Learning-rate and independent GF-reference checks complete", flush=True)
    # Exact replay on the recorded environment, including all stochastic draws.
    replay_spec = {**learning_spec, "model": {**learning_spec["model"], "replicates": 1}}
    a, _ = simulate_sgd_experiment(replay_spec)
    b, _ = simulate_sgd_experiment(replay_spec)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    batch_spec = dict(study_id="sgd_batch_noise", model=dict(
        d=32, r=16, rs=8, seed=20261118, replicates=8, method="DOP853", rtol=1e-11, atol=1e-13),
        sgd=[dict(label=f"batch={batch}, noise={sigma:g}", learning_rate=.001, batch_size=batch,
                  steps=2000, save_every=40, noise_std=sigma) for sigma in (0., .5) for batch in (16, 64, 256)])
    run_sgd_experiment(batch_spec, output / "batch-noise")
    batch_raw = read_frame(output / "batch-noise/trajectories.csv")
    reps, batches = error_summary(paired_errors(batch_raw))
    reps.to_csv(output / "batch_noise_replicate_errors.csv", index=False)
    batches.to_csv(output / "batch_noise_errors.csv", index=False)
    print("Batch-size and observation-noise checks complete", flush=True)
    dimension_rows = []
    for d in (16, 32, 64):
        spec = dict(study_id=f"sgd_dimension_{d}", model=dict(d=d, r=d//2, rs=d//4, seed=20261118, replicates=4),
                    sgd=[dict(label="SGD h=0.001, batch=128", steps=2000, save_every=40)])
        run_sgd_experiment(spec, output / f"dimension-{d}")
        raw = read_frame(output / f"dimension-{d}/trajectories.csv")
        _, errors = error_summary(paired_errors(raw))
        metadata = json.loads((output / f"dimension-{d}/metadata.json").read_text())
        diag = read_frame(output / f"dimension-{d}/solver_diagnostics.csv")
        dimension_rows.append(dict(d=d, r=d//2, rs=d//4, simulation_seconds=metadata["simulation_seconds"],
                                   sgd_seconds=float(diag[diag.algorithm == "SGD"].runtime_seconds.sum()),
                                   gf_seconds=float(diag[diag.algorithm == "GF"].runtime_seconds.sum()),
                                   mean_risk_rmse=float(errors.mean_risk_rmse.iloc[0]),
                                   mean_bias_rmse=float(errors.mean_bias_rmse.iloc[0]),
                                   minimum_gap_to_floor=float(raw.gap_to_floor.min())))
        print(f"Dimension {d}: finite trajectories and saved results", flush=True)
    pd.DataFrame(dimension_rows).to_csv(output / "dimension_checks.csv", index=False)
    stability = stability_checks(output)
    figures(output, learning, euler, batches, stability)
    demo_spec = json.loads(Path("configs/sgd_demo.json").read_text())
    run_sgd_experiment(demo_spec, output / "demo")
    summary = dict(gradient_max_abs_z=float(gradients.max_abs_z.max()), exact_replay=True,
                   gf_reference_max_risk_difference=float(references[references.comparison == "tight RK45"].maximum_risk_difference.max()),
                   gf_reference_max_bias_difference=float(references[references.comparison == "tight RK45"].maximum_bias_difference.max()),
                   learning_rate_results=learning.to_dict(orient="records"),
                   batch_noise_results=batches.to_dict(orient="records"),
                   total_detected_unstable_runs=int(stability.failures.sum()), stability_runs=int(stability.runs.sum()),
                   elapsed_seconds=perf_counter()-start)
    _save_json(output / "validation.json", summary)
    print(f"Complete: {output}; {summary['elapsed_seconds']:.2f}s; {summary['total_detected_unstable_runs']}/60 stress runs failed as recorded", flush=True)


if __name__ == "__main__":
    main()
