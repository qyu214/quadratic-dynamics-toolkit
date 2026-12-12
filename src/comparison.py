"""Condition-aware summaries and overlaid learning curves for Phase 1."""
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import _add_mc_intervals


CONDITION_COLUMNS = [
    "study_id", "condition_id", "label", "alpha", "beta", "d", "r", "rs", "rank_floor",
]


def read_result_csv(path):
    """Read experiment CSVs without reinterpreting names or losing float precision.

    Names such as ``NA``, ``null`` and ``001`` are valid experiment/condition
    labels. Explicit text types preserve them while numeric missing values
    (for example one-replicate uncertainty) retain their NaN meaning.
    """
    float_columns = ("alpha", "beta", "time", "final_time", "rank_floor", "mean_risk", "sd_risk",
                     "mean_abs_bias", "mcse_risk", "mean_gap_to_floor", "ci95_low", "ci95_high",
                     "population_risk", "bias_mismatch", "gap_to_floor", "learning_rate",
                     "peak_risk", "rhs_seconds", "risk_seconds", "integration_seconds",
                     "runtime_seconds")
    converters = {name: lambda value: float(value) if value else float("nan") for name in float_columns}
    return pd.read_csv(path, keep_default_na=False, converters=converters,
                       dtype={name: str for name in ("study_id", "condition_id", "label")})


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


def comparison_figure(summary, scale="linear", *, metric="risk", show_floors=True,
                      show_intervals=True):
    """Build a figure from existing summaries without rerunning simulations.

    For metric='gap', subtract each condition's own floor from both its mean
    and CI limits. SD/MCSE are unchanged by this constant shift. Nonpositive
    values are masked on log axes, never clipped in the data or connected
    across missing points. The caller owns the returned Figure.
    """
    # FigureCanvasAgg keeps the CLI headless without changing the global backend
    # used by the preserved Project 3 plotting scripts or a future notebook.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if scale not in ("linear", "loglog"):
        raise ValueError(f"unsupported plot scale: {scale}")
    if metric not in ("risk", "gap"):
        raise ValueError(f"unsupported risk metric: {metric}")
    fig = Figure(figsize=(9, 5.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    any_visible = False
    for _, group in summary.groupby(["study_id", "condition_id"], sort=False):
        group = group.sort_values("time")
        x = group.time.to_numpy()
        shift = group.rank_floor.to_numpy() if metric == "gap" else 0.0
        mean = group.mean_risk.to_numpy() - shift
        low, high = group.ci95_low.to_numpy() - shift, group.ci95_high.to_numpy() - shift
        visible = np.isfinite(mean)
        if scale == "loglog":
            visible &= (x > 0) & (mean > 0)
        any_visible |= bool(visible.any())
        # NaNs keep a line from spanning an omitted zero/negative gap.
        line, = ax.plot(x, np.where(visible, mean, np.nan), label=group.label.iloc[0], linewidth=2)
        if show_intervals:
            interval = visible & np.isfinite(low) & np.isfinite(high)
            if scale == "loglog":
                interval &= low > 0
            ax.fill_between(x, low, high, where=interval, color=line.get_color(), alpha=0.15)
        if show_floors:
            floor = 0.0 if metric == "gap" else float(group.rank_floor.iloc[0])
            if scale == "linear" or floor > 0:
                floor_x = x[x > 0] if scale == "loglog" else x
                ax.plot(floor_x, np.full(len(floor_x), floor), color=line.get_color(),
                        linestyle="--", linewidth=1, alpha=0.7)
    if scale == "loglog":
        # Supply valid limits for the legitimate all-zero-gap case.
        if not any_visible:
            ax.set_xlim(1, 10)
            ax.set_ylim(1e-12, 1)
        ax.set_xscale("log")
        ax.set_yscale("log")
    if not any_visible:
        ax.text(0.5, 0.5, "No positive values to display" if scale == "loglog" else "No values to display",
                transform=ax.transAxes, ha="center", va="center")
    ax.set(xlabel="Gradient-flow time",
           ylabel="Population excess risk" if metric == "risk" else "Risk minus rank-constrained floor",
           title="Quadratic-network learning dynamics")
    ax.grid(True, which="major", alpha=0.2)
    if not summary.empty:
        ax.legend(title="Condition", fontsize=9)
    notes = []
    if show_intervals:
        notes.append("Shading: pointwise 95% t intervals across initializations")
    if show_floors:
        notes.append("Dashed: rank floors" if metric == "risk" else "Dashed: zero gap (linear axes)")
    if notes:
        fig.supxlabel(" · ".join(notes), fontsize=9)
    return fig


def plot_comparison(summary, output_dir, scales=("linear", "loglog")):
    """Save the Phase 1 risk figures with the original filenames and defaults."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for scale in scales:
        fig = comparison_figure(summary, scale)
        for extension in ("png", "pdf"):
            path = output_dir / f"learning_curves_{scale}.{extension}"
            fig.savefig(path, dpi=180)
            paths.append(path)
        fig.clear()
    return paths
