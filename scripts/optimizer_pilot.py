"""Reproduce the bounded Optimizer Explorer pilot through its public experiment API.

Run from the repository root with one BLAS thread. Every saved subdirectory is
an Explorer experiment that can also be reopened independently in Streamlit.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.stats import t

from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.optimizer_experiments import run_experiment
from src.optimizers import polar_direction, ns_direction
from src.sgd import batch_loss_and_gradients, batch_seed_sequences, sample_batch
from src.sgd_experiments import initial_state


METHODS = ("sgd", "momentum", "polar", "muon")
# Actual W learning rates; the two Muons use identical candidate grids.
RATES = {"sgd": [.032, .128, .512], "momentum": [.004, .016, .064],
         "polar": [.008, .032, .128], "muon": [.008, .032, .128]}
SEEDS = {"timing": (34011, 44011), "tuning": (34012, 44012),
         "evaluation": (34013, 44013)}
DIMENSIONS = (16, 32, 64)
BETAS = (.1, .35, .6)
COLORS = dict(zip(METHODS, ["#285593", "#9a530c", "#086651", "#92386f"]))


def optimizer(method, lr, batch=32, label=None):
    opt = dict(label=label or method, algorithm=method, lr=lr, batch_size=batch,
               bias_lr=.02, bias_rule="sgd", weight_decay=0.)
    if method != "sgd":
        opt.update(momentum=.9, nesterov=True)
    if method in ("muon", "polar"):
        opt.update(shape_scale="original")
    if method == "muon":
        opt.update(precision="float64", ns_steps=5)
    return opt


def spec(stage, d, beta, replicates, optimizers, protocol="steps", budget=64):
    init_seed, data_seed = SEEDS[stage]
    return dict(study_id=f"pilot_{stage}", model=dict(d=d, r=d//2, rs=d//4,
                alpha=.7-beta, beta=beta, replicates=replicates, seed=init_seed,
                initialization_std="paper", bias_initialization="normal", risk_evaluator="auto"),
                data_seed=data_seed, noise_std=0., protocol=protocol, budget=budget,
                save_every=4, optimizers=optimizers)


def collect(root, name, experiment):
    directory = root / name
    run_experiment(experiment, directory)
    raw = pd.read_csv(directory/"trajectories.csv", float_precision="round_trip")
    runs = pd.read_csv(directory/"runs.csv", float_precision="round_trip")
    model = experiment["model"]
    if not runs.groupby("replicate").initial_state_sha256.nunique().eq(1).all():
        raise AssertionError("Cross-method initialization mismatch")
    assert len(runs) == model["replicates"] * len(experiment["optimizers"])
    for frame in [raw, runs]:
        frame["d"], frame["beta"], frame["experiment"] = model["d"], model["beta"], name
    return raw, runs


def endpoints(raw, runs):
    last = raw.sort_values("step").drop_duplicates(["label", "replicate"], keep="last")
    observed = last[["label", "replicate", "step", "samples", "population_risk", "gap_to_floor", "bias_mismatch"]]
    merged = runs.merge(observed, on=["label", "replicate"], how="left", validate="one_to_one", suffixes=("_run", ""))
    # Never turn a finite failure prefix into a successful endpoint.
    missing = merged.step.ne(merged.steps_planned) | ~merged.status.isin(["bounded_finite", "exploding_finite"])
    merged.loc[missing, ["population_risk", "gap_to_floor", "bias_mismatch"]] = np.nan
    return merged


def select_rates(data):
    records, selected = [], {}
    for method in METHODS:
        candidates = []
        for lr in RATES[method]:
            g = data[data.label == f"{method}-{lr:g}"]
            if len(g) != 4:
                raise ValueError("Tuning needs four complete trial records per candidate")
            eligible = g.status.eq("bounded_finite").all() and g.gap_to_floor.notna().all()
            score = g.gap_to_floor.mean() if eligible else np.nan
            records.append(dict(algorithm=method, lr=lr, planned=len(g),
                                bounded=g.status.eq("bounded_finite").sum(), score=score))
            if eligible:
                candidates.append((score, lr))
        if not candidates:
            raise ValueError(f"No eligible rate for {method}; retained tuning runs for inspection")
        selected[method] = min(candidates)[1]
    return pd.DataFrame(records), selected


def interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        return np.nan, np.nan, np.nan
    mean = values.mean()
    half = t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values))
    return mean, mean-half, mean+half


def paired_summaries(table):
    summary = []
    for (d, beta, group), trials in table.groupby(["d", "beta", "experiment"]):
        base = trials[trials.label == "sgd"].set_index("replicate")
        for method in METHODS:
            sample = trials[trials.label == method].set_index("replicate").sort_index()
            if set(sample.index) != set(base.index):
                raise ValueError("Unmatched trial records")
            row = dict(d=d, beta=beta, experiment=group, algorithm=method, n=len(sample))
            for metric in ["gap_to_floor", "population_risk", "bias_mismatch", "elapsed_seconds"]:
                for suffix, value in zip(("mean", "low", "high"), interval(sample[metric])):
                    row[f"{metric}_{suffix}"] = value
            for suffix, value in zip(("mean", "low", "high"), interval(sample.gap_to_floor - base.gap_to_floor)):
                row[f"paired_gap_minus_sgd_{suffix}"] = value
            for status in ["bounded_finite", "exploding_finite", "nonfinite", "numerical_failure"]:
                row[status] = (sample.status == status).sum()
            summary.append(row)
    return pd.DataFrame(summary)


def geometry(d, beta):
    # Start both matrix transforms from identical parameters, samples and EMA.
    # At the first zero-buffer Nesterov update H=(1-mu**2)*g.
    cfg = SimulationConfig(d=d, r=d//2, rs=d//4, alpha=.7-beta, beta=beta,
                           seed=SEEDS["evaluation"][0], initialization_std="paper",
                           bias_initialization="normal")
    lam, teacher = make_diagonal_spectrum(d, beta, .7-beta, d//2)
    rows = []
    for rep in range(8):
        W, b, _ = initial_state(cfg, rep)
        seeds = batch_seed_sequences(SEEDS["evaluation"][1], d, d//4, rep)
        streams = [np.random.default_rng(np.random.SeedSequence(seq)) for seq in seeds]
        X, y = sample_batch(*streams, 32, lam, teacher, 0.)
        _, grad, _ = batch_loss_and_gradients(W, b, X, y)
        H = (1-.9**2)*grad
        p, n = polar_direction(H), ns_direction(H, steps=5, precision="float64")
        pn, nn = np.linalg.norm(p), np.linalg.norm(n)
        sv = np.linalg.svd(n, compute_uv=False)
        rows.append(dict(d=d, beta=beta, replicate=rep, rank=np.linalg.matrix_rank(H),
                         relative_frobenius_error=np.linalg.norm(n-p)/pn,
                         norm_ratio=nn/pn, cosine=np.vdot(n,p)/(nn*pn),
                         smallest_ns_singular_value=sv[-1], largest_ns_singular_value=sv[0]))
    return rows


def plot_results(output, curves, summary, geometry_table):
    fig = Figure(figsize=(10.5, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 3, sharex=True, sharey="row")
    for i, d in enumerate(DIMENSIONS):
        for j, beta in enumerate(BETAS):
            ax = axes[i,j]
            part = curves[(curves.d == d) & (curves.beta == beta)]
            for method in METHODS:
                g = part[part.label == method]
                values = [(step, *interval(at_step.gap_to_floor)) for step, at_step in g.groupby("step") if len(at_step) == 8]
                if values:
                    x, mean, lo, hi = np.array(values).T
                    ax.plot(x, mean, color=COLORS[method], label=method)
                    ax.fill_between(x, lo, hi, color=COLORS[method], alpha=.13)
            ax.axhline(0., linewidth=.7, color="gray", linestyle=":")
            ax.set_title(f"d={d}, β={beta:g}")
            if i == 2:
                ax.set_xlabel("Optimizer updates")
            if j == 0:
                ax.set_ylabel("Risk minus rank floor")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Held-out mean gap with pointwise 95% t intervals")
    fig.savefig(output/"heldout_curves.png", dpi=150)
    fig.savefig(output/"heldout_curves.pdf")
    fig = Figure(figsize=(9,3.7), layout="constrained")
    FigureCanvasAgg(fig)
    ax, bx = fig.subplots(1,2)
    for method in METHODS:
        g = summary[summary.algorithm == method].groupby("d").elapsed_seconds_mean.mean()
        ax.plot(g.index, 1000*g, "o-", color=COLORS[method], label=method)
    ax.set(xlabel="Dimension", ylabel="Mean milliseconds per 64 updates", title="Timed trajectories")
    ax.legend(fontsize=8)
    for beta,g in geometry_table.groupby("beta"):
        values = [(d,*interval(part.relative_frobenius_error)) for d,part in g.groupby("d")]
        x,mean,lo,hi = np.array(values).T
        bx.errorbar(x,mean,yerr=[mean-lo,hi-mean],capsize=3,marker="o",label=f"β={beta:g}")
    bx.set(xlabel="Dimension",ylabel="Relative Frobenius discrepancy",title="Five polynomial steps vs SVD at update one")
    bx.legend(fontsize=8)
    fig.savefig(output/"cost_geometry.png",dpi=150)
    fig.savefig(output/"cost_geometry.pdf")


def run(output, include_bf16=False):
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    plan = dict(dimensions=DIMENSIONS, betas=BETAS, alpha_plus_beta=.7, rates=RATES,
                seed_pairs=SEEDS, timing_replicates=3, tuning_replicates=4,
                evaluation_replicates=8, common_steps=64, common_batch=32,
                extra_sample_budget=2048, extra_batch=128,
                precision_subset=include_bf16, selection="minimum complete bounded mean tuning gap, tie by smaller lr")
    (output/"design.json").write_text(json.dumps(plan, indent=2)+"\n")
    benchmark = []
    for d in DIMENSIONS:
        options = [optimizer(m, RATES[m][0]) for m in METHODS]
        _, runs = collect(output, f"timing_d{d}", spec("timing", d, .35, 3, options, budget=16))
        benchmark.append(runs)
        print(f"Timed all four optimizers at d={d}, 16 updates × 3 replicates", flush=True)
    timings = pd.concat(benchmark, ignore_index=True)
    timings = timings.groupby(["d", "label"], as_index=False).agg(
        median_seconds=("elapsed_seconds", "median"), min_seconds=("elapsed_seconds", "min"),
        max_seconds=("elapsed_seconds", "max"), replicates=("elapsed_seconds", "size"))
    timings.to_csv(output/"timing.csv", index=False)
    projected = 4 * 8 * 3 * timings.median_seconds.sum()
    print(f"Short-run projection for the main 288 trajectories: {projected:.2f} seconds", flush=True)

    options = [optimizer(m, rate, label=f"{m}-{rate:g}") for m in METHODS for rate in RATES[m]]
    raw, runs = collect(output, "tuning", spec("tuning", 32, .35, 4, options))
    tuning, chosen = select_rates(endpoints(raw, runs))
    tuning.to_csv(output/"tuning_scores.csv", index=False)
    (output/"selected_rates.json").write_text(json.dumps(chosen, indent=2)+"\n")
    print("Selected rates", chosen, flush=True)
    options = [optimizer(m, chosen[m]) for m in METHODS]
    outcomes, trajectories, geometry_rows = [], [], []
    for d in DIMENSIONS:
        for beta in BETAS:
            name = f"heldout_d{d}_beta{beta:g}"
            raw, runs = collect(output, name, spec("evaluation", d, beta, 8, options))
            outcomes.append(endpoints(raw, runs))
            trajectories.append(raw)
            geometry_rows.extend(geometry(d, beta))
    primary = pd.concat(outcomes, ignore_index=True)
    summary = paired_summaries(primary)
    summary.to_csv(output/"heldout_summary.csv", index=False)
    geometry_table = pd.DataFrame(geometry_rows)
    geometry_table.to_csv(output/"update_geometry.csv", index=False)

    options_b128 = [optimizer(m, chosen[m], batch=128) for m in METHODS]
    raw, runs = collect(output, "sample_budget_b128", spec("evaluation", 32, .35, 8, options_b128,
                                                           protocol="samples", budget=2048))
    bigger = endpoints(raw, runs)
    baseline = primary[(primary.d == 32) & (primary.beta == .35)]
    pair = bigger.merge(baseline, on=["label", "replicate"], validate="one_to_one", suffixes=("_128","_32"))
    assert pair.initial_state_sha256_128.eq(pair.initial_state_sha256_32).all()
    budget_rows = []
    for method, g in pair.groupby("label"):
        means = interval(g.gap_to_floor_128 - g.gap_to_floor_32)
        budget_rows.append(dict(algorithm=method, n=len(g), budget=2048,
                                gap_b32=interval(g.gap_to_floor_32)[0], gap_b128=interval(g.gap_to_floor_128)[0],
                                difference=means[0], low=means[1], high=means[2]))
    pd.DataFrame(budget_rows).to_csv(output/"batch_budget_pairs.csv", index=False)
    if include_bf16:
        opt = optimizer("muon", chosen["muon"], label="muon_bf16")
        opt["precision"] = "torch_bf16"
        raw, runs = collect(output, "precision_subset", spec("evaluation", 32, .35, 8, [opt]))
        bf = endpoints(raw, runs)
        baseline = baseline[baseline.label == "muon"]
        pair = bf.merge(baseline, on="replicate", validate="one_to_one", suffixes=("_bf16","_64"))
        pair[["replicate","status_bf16","step_bf16","gap_to_floor_bf16","gap_to_floor_64",
              "elapsed_seconds_bf16","elapsed_seconds_64"]].to_csv(output/"precision_pairs.csv", index=False)
    plot_results(output, pd.concat(trajectories, ignore_index=True), summary, geometry_table)
    stats = dict(elapsed_seconds=perf_counter()-start,
                 main_trajectory_seconds=float(primary.elapsed_seconds.sum()),
                 benchmark_projected_main_seconds=float(projected),
                 timing_trajectories=36, tuning_trajectories=len(tuning)*4,
                 heldout_trajectories=len(primary), extra_sample_budget_trajectories=len(bigger),
                 precision_subset_trajectories=8 if include_bf16 else 0)
    (output/"pilot_metadata.json").write_text(json.dumps(stats, indent=2)+"\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New pilot directory")
    parser.add_argument("--include-bf16", action="store_true", help="Also run the optional pinned PyTorch kernel")
    print(run(**vars(parser.parse_args())))
