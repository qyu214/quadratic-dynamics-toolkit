"""Condition-aware summaries and overlaid learning curves for Phase 1."""
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import _add_mc_intervals


CONDITION_COLUMNS = [
    "study_id", "condition_id", "label", "alpha", "beta", "d", "r", "rs", "rank_floor",
]


def summarize_results(raw):
    """Mean, sample SD, MCSE and pointwise t intervals across initializations.

    condition_id identifies *all* simulation settings, including rank, seed,
    initialization, time grid and solver tolerances. Each replicate contributes
    one observation per time. With one replicate, uncertainty is undefined (NaN).
    """
    run_keys = ["study_id", "condition_id", "replicate", "time"]
    if raw.duplicated(run_keys).any():
        raise ValueError("duplicate replicate/time observations")
    summary = raw.groupby(CONDITION_COLUMNS + ["time"], sort=False, as_index=False).agg(
        mean_risk=("population_risk", "mean"),
        sd_risk=("population_risk", "std"),
        n=("population_risk", "size"),
        mean_abs_bias=("bias_mismatch", lambda s: float(np.mean(np.abs(s)))),
    )
    summary["mcse_risk"] = summary["sd_risk"] / np.sqrt(summary["n"])
    summary["mean_gap_to_floor"] = summary["mean_risk"] - summary["rank_floor"]
    summary = _add_mc_intervals(summary)
    endpoints = (summary.sort_values("time", kind="stable")
                 .groupby(["study_id", "condition_id"], sort=False).tail(1)
                 .rename(columns={"time": "final_time"}).reset_index(drop=True))
    return summary, endpoints


def plot_comparison(summary, output_dir, scales=("linear", "loglog")):
    """Save means, pointwise 95% intervals, and oracle floors in PNG/PDF.

    Log plots omit t=0 and nonpositive values, without clipping data. A zero
    floor has no logarithm and is shown only on the linear plot. These floors
    describe representational capacity, not a guarantee of GF convergence.
    """
    # FigureCanvasAgg keeps the CLI headless without changing the global backend
    # used by the preserved Project 3 plotting scripts or a future notebook.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for scale in scales:
        if scale not in ("linear", "loglog"):
            raise ValueError(f"unsupported plot scale: {scale}")
        fig = Figure(figsize=(9, 5.8), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for _, group in summary.groupby(["study_id", "condition_id"], sort=False):
            group = group.sort_values("time")
            x, mean = group.time.to_numpy(), group.mean_risk.to_numpy()
            low, high = group.ci95_low.to_numpy(), group.ci95_high.to_numpy()
            visible = np.ones(len(x), dtype=bool)
            if scale == "loglog":
                visible = (x > 0) & (mean > 0)
            label = group.label.iloc[0]
            line, = ax.plot(x[visible], mean[visible], label=label, linewidth=2)
            interval = visible & np.isfinite(low) & np.isfinite(high)
            if scale == "loglog":
                interval &= low > 0
            ax.fill_between(x, low, high, where=interval, color=line.get_color(), alpha=0.15)
            floor = float(group.rank_floor.iloc[0])
            if scale == "linear" or floor > 0:
                ax.plot(x[visible], np.full(visible.sum(), floor), color=line.get_color(),
                        linestyle="--", linewidth=1, alpha=0.7)
        if scale == "loglog":
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set(xlabel="Gradient-flow time", ylabel="Population excess risk",
               title="Quadratic-network learning dynamics")
        ax.grid(True, which="major", alpha=0.2)
        ax.legend(title="Condition", fontsize=9)
        fig.supxlabel("Shading: pointwise 95% t intervals across initializations · Dashed: rank floors",
                      fontsize=9)
        for extension in ("png", "pdf"):
            path = output_dir / f"learning_curves_{scale}.{extension}"
            fig.savefig(path, dpi=180)
            paths.append(path)
        fig.clear()
    return paths
