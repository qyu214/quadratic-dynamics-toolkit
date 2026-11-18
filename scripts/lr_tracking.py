"""Compare online SGD with its population drift at fixed time and at fixed sample count."""
import argparse
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.experiments import _save_json
from src.methods import solve_paper_population_gf
from src.methods_optimized import solve_paper_population_gf_optimized
from src.optimizer_experiments import _statistics, run_experiment
from src.sgd_experiments import initial_state


# Prespecified dyadic rates allow exact common observation times without SGD interpolation.
RATES = tuple(2.**-i for i in (9, 8, 7, 6, 5))
PAPER_TIMES = np.arange(5) / 16
MODEL = dict(d=32, r=8, rs=4, alpha=.1, beta=.6, initialization_std="paper",
             bias_initialization="normal", seed=41901, replicates=6)
DATA_SEED = 41902
DELTA = .05
SAMPLES = 256


def gf_clock(paper_times, delta, rs):
    """Match the paper SGD mean drift of both W and b using the toolkit GF field."""
    return np.asarray(paper_times) / rs, delta / rs


def observation_steps(times, rate):
    steps = np.rint(times / rate).astype(int)
    if not np.allclose(steps * rate, times, rtol=1e-14, atol=0):
        raise ValueError("Every observation time must coincide with an SGD update")
    return steps


def plot_summary(summary, path):
    fig = Figure(figsize=(10, 3.7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    metrics = [("endpoint_risk", "Terminal population risk", f"{SAMPLES} fresh samples"),
               ("risk_rmse", "Risk tracking RMSE", "Common time s = 0.25"),
               ("mismatch_rmse", "Bias mismatch tracking RMSE", "Common time s = 0.25")]
    for ax, (metric, ylabel, title) in zip(axes, metrics):
        mean = summary[metric]
        ax.errorbar(summary.rate, mean, yerr=[mean-summary[metric+"_low"],
                    summary[metric+"_high"]-mean], fmt="o-", color="#205880", capsize=3)
        ax.set(xlabel="Matrix rate η", ylabel=ylabel, title=title, xscale="log")
        ax.set_xticks(RATES, [f"1/{round(1/r)}" for r in RATES])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", alpha=.2)
    fig.savefig(path, dpi=150)


def run(output):
    model = SimulationConfig(**MODEL)
    steps = {rate: observation_steps(PAPER_TIMES, rate) for rate in RATES}
    if max(s[-1] for s in steps.values()) > SAMPLES:
        raise ValueError("Tracking horizon exceeds the available samples")
    cfg = dict(study_id="lr_tracking", protocol="samples", budget=SAMPLES, data_seed=DATA_SEED,
               noise_std=0., model=MODEL, save_every=gcd(*(int(s[1]) for s in steps.values())),
               optimizers=[dict(label="rate_"+str(i), algorithm="sgd", lr=rate, batch_size=1,
                                bias_lr=rate/DELTA) for i, rate in enumerate(RATES)])
    times, solver_delta = gf_clock(PAPER_TIMES, DELTA, model.rs)
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output/"design.json", dict(explorer=cfg, paper_times=PAPER_TIMES.tolist(),
               delta=DELTA, solver_times=times.tolist(), solver_delta=solver_delta,
               gf_primary="DOP853 low-rank", gf_crosscheck="RK45 dense",
               rtol=1e-11, atol=1e-13, reference_error_limit=2e-9))
    bundle = run_experiment(cfg, output/"explorer")
    raw = pd.read_csv(bundle/"trajectories.csv", converters={"population_risk": float, "bias_mismatch": float})
    runs = pd.read_csv(bundle/"runs.csv")
    lam, teacher = make_diagonal_spectrum(model.d, model.beta, model.alpha, model.r)
    points, records, checks = [], [], []
    for rep in range(model.replicates):
        W, b, _ = initial_state(model, rep)
        opts = dict(rtol=1e-11, atol=1e-13, delta=solver_delta)
        _, risk, mismatch = solve_paper_population_gf_optimized(
            W, b, lam, teacher, times, method="DOP853", **opts)
        _, dense_risk, dense_mismatch = solve_paper_population_gf(
            W, b, lam, np.diag(teacher), times, **opts)
        errors = np.max(np.abs([risk-dense_risk, mismatch-dense_mismatch]), axis=1)
        if not np.isfinite(errors).all() or errors.max() > 2e-9:
            raise RuntimeError(f"GF references disagree in replicate {rep}: {errors}")
        checks.append(dict(replicate=rep, max_risk_difference=errors[0],
                           max_mismatch_difference=errors[1]))
        for entry in cfg["optimizers"]:
            label, rate = entry["label"], entry["lr"]
            path = raw[(raw.label == label) & (raw.replicate == rep)].set_index("step")
            status = runs[(runs.label == label) & (runs.replicate == rep)].iloc[0]
            selected = path.reindex(steps[rate])
            observed = selected.population_risk.to_numpy()
            bias = selected.bias_mismatch.to_numpy()
            for j, step in enumerate(steps[rate]):
                points.append(dict(replicate=rep, rate=rate, step=step, paper_time=PAPER_TIMES[j],
                              solver_time=times[j], gf_risk=risk[j], sgd_risk=observed[j],
                              gf_mismatch=mismatch[j], sgd_mismatch=bias[j]))
            records.append(dict(replicate=rep, rate=rate, tracking_samples=steps[rate][-1],
                           endpoint_status=status.status, init_hash=status.initial_state_sha256,
                           endpoint_risk=path.population_risk.get(SAMPLES, np.nan),
                           risk_rmse=np.sqrt(np.mean((observed[1:]-risk[1:])**2)),
                           mismatch_rmse=np.sqrt(np.mean((bias[1:]-mismatch[1:])**2))))
    records = pd.DataFrame(records)
    summary = []
    for rate, group in records.groupby("rate"):
        row = dict(rate=rate, tracking_samples=group.tracking_samples.iloc[0], n=len(group))
        for metric in ("endpoint_risk", "risk_rmse", "mismatch_rmse"):
            available = group[metric].dropna()
            row[metric+"_count"] = len(available)
            for suffix, value in zip(("", "_low", "_high", "_sd"), _statistics(available, len(group))):
                row[metric+suffix] = value
        summary.append(row)
    summary = pd.DataFrame(summary)
    for name, data in (("tracking", points), ("replicates", records),
                       ("gf_crosscheck", checks), ("summary", summary)):
        pd.DataFrame(data).to_csv(output/(name+".csv"), index=False)
    plot_summary(summary, output/"tracking.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
