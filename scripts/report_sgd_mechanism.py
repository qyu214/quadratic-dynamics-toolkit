"""Analyze a saved paired path study without rerunning SGD."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.optimizer_experiments import _statistics
from src.sgd_component_drift import frozen_window_weights

KEY = ["lr", "delta", "replicate"]
COMPONENTS = ("total", "feature", "bias")
DELTA_COLORS = {.05: "#a04c27", .20: "#176e80"}
HORIZON = 256
WINDOW = 64
N_REPS = 16


def summarize(series, n):
    values = series.dropna()
    mean, lo, hi, _ = _statistics(values, n)
    return dict(n=len(values), n_planned=n, mean=mean, low=lo, high=hi)


def path_diagnostics(paths, checkpoints):
    """One row per independent path, with misses of the illustrative region retained."""
    records = []
    for (lr, delta, rep), path in paths.groupby(KEY):
        cp = checkpoints[(checkpoints.lr == lr) & (checkpoints.delta == delta) &
                         (checkpoints.replicate == rep) & (checkpoints.step < HORIZON)]
        inside = (path.population_risk <= 4) & (path.trace_M <= 2) & (path.gradient_energy >= .05)
        complete = (path.step == HORIZON).any()
        negative = cp.conditional_total_drift < 0
        weight_f, weight_b, _ = frozen_window_weights(lr, delta, WINDOW)
        phidrift = weight_f*cp.conditional_feature_drift + weight_b*cp.conditional_bias_drift
        checked = cp.conditional_total_drift.notna() & phidrift.notna()
        s = lr/delta
        source_term = s**2 * cp.feature_risk  # noise-free pilot
        bias_coupling = cp.conditional_bias_drift - (((1-s)**2-1)*cp.bias_risk + source_term)
        tracking_forcing = bias_coupling - s/(2-s)*cp.conditional_feature_drift
        # Oriented slow minus fast on each *same state* irrespective of which path produced it.
        direction = 1 if delta == .05 else -1
        same_state = direction*(cp.alternate_total_drift-cp.conditional_total_drift)
        excursions = path.loc[~inside, "step"]
        records.append(dict(lr=lr, delta=delta, replicate=rep, complete=complete,
            min_G=path.gradient_energy.min(), max_v=path.trace_M.max(), max_R=path.population_risk.max(),
            first_region_exit=excursions.iloc[0] if len(excursions) else np.nan,
            n_finite_states=len(path), n_in_region=int(inside.sum()),
            n_risk_above=int((path.population_risk > 4).sum()), n_trace_above=int((path.trace_M > 2).sum()),
            n_energy_below=int((path.gradient_energy < .05).sum()), n_forecasts=int(checked.sum()),
            n_negative_total=int((checked & negative).sum()),
            n_negative_potential=int((checked & (phidrift < 0)).sum()),
            avg_abs_coupling=bias_coupling.abs().mean() if checked.sum()==8 else np.nan,
            avg_abs_forcing=tracking_forcing.abs().mean() if checked.sum()==8 else np.nan,
            avg_bias_noise_input=source_term.mean() if checked.sum()==8 else np.nan,
            n_positive_R_negative_potential=int((checked & (cp.conditional_total_drift > 0) & (phidrift < 0)).sum()),
            n_spectral_covered=int((checked & (cp.spectral_certificate >= lr)).sum()),
            same_state_slow_minus_fast=same_state.mean() if same_state.notna().sum() == 8 else np.nan))
    return pd.DataFrame(records)


def future_windows(paths):
    records = []
    for (lr, delta, rep), path in paths.groupby(KEY):
        states = path.set_index("step").sort_index()
        weight_f, weight_b, _ = frozen_window_weights(lr, delta, WINDOW)
        for step in range(0, HORIZON, WINDOW):
            forecast = actual = np.nan
            if step in states.index:
                initial = states.loc[step]
                forecast = weight_f*initial.feature_risk + weight_b*initial.bias_risk
                future = states.loc[step+1:step+WINDOW]
                if len(future) == WINDOW:
                    actual = future.population_risk.mean()
            records.append(dict(lr=lr, delta=delta, replicate=rep, step=step,
                                frozen_weight_forecast=forecast, realized_window_risk=actual,
                                realized_minus_frozen=actual-forecast))
    return pd.DataFrame(records)


def drift_budgets(steps):
    """Sum actual predictable increments. A missing increment invalidates the later budget."""
    records = []
    for (lr, delta, rep), path in steps.groupby(KEY):
        path = path.set_index("step").reindex(range(HORIZON))
        wf, wb, _ = frozen_window_weights(lr, delta, WINDOW)
        for mode in ("conditional", "realized"):
            path[mode+"_potential_drift"] = wf*path[mode+"_feature_drift"] + wb*path[mode+"_bias_drift"]
        for quantity in (*COMPONENTS, "potential"):
            actual = path[f"realized_{quantity}_drift"]
            prediction = path[f"conditional_{quantity}_drift"]
            cumulative = pd.DataFrame(dict(predicted=prediction.cumsum(skipna=False),
                                           observed=actual.cumsum(skipna=False)))
            cumulative["innovation"] = cumulative.observed - cumulative.predicted
            cumulative.index = cumulative.index + 1
            cumulative.loc[0] = (0., 0., 0.)
            records.append(cumulative.sort_index().rename_axis("step").reset_index().assign(
                lr=lr, delta=delta, replicate=rep, quantity=quantity))
    return pd.concat(records, ignore_index=True)


def plot_risks(paths, out):
    fig = Figure(figsize=(12, 6.8), layout="constrained")
    FigureCanvasAgg(fig)
    rates = sorted(paths.lr.unique())
    axes = fig.subplots(3, len(rates), sharex=True, squeeze=False)
    for col, lr in enumerate(rates):
        data = paths[paths.lr == lr]
        axes[0,col].set_title(f"η = {lr:.5f}")
        for row, (metric, label) in enumerate((("population_risk","Population risk"),
                ("feature_risk","Feature risk"), ("bias_risk","Bias risk"))):
            ax = axes[row,col]
            for delta, group in data.groupby("delta"):
                # Break the line wherever a planned seed is lost.
                stats = group.groupby("step")[metric].agg(["mean","count"])
                valid = stats["count"] == N_REPS
                ax.plot(stats.index, stats["mean"].where(valid), color=DELTA_COLORS[delta], lw=1.25)
            if col == 0:
                ax.set_ylabel(label)
            if row == 2:
                ax.set_xlabel("Online updates")
            ax.grid(axis="y", alpha=.2)
    handles = [Line2D([0],[0],color=color,label=f"δ = {d:g}") for d,color in DELTA_COLORS.items()]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(out/"risk_components.png", dpi=150)


def plot_individual(paths, out):
    """Fixed replicate 0 shows the fluctuations lost in a cohort mean."""
    fig = Figure(figsize=(12, 5.3), layout="constrained")
    FigureCanvasAgg(fig)
    rates = sorted(paths.lr.unique())
    axes = fig.subplots(2, len(rates), sharex=True, sharey="col")
    for i, delta in enumerate(sorted(DELTA_COLORS)):
        for j, rate in enumerate(rates):
            ax = axes[i,j]
            path = paths[(paths.replicate == 0) & (paths.delta == delta) & (paths.lr == rate)]
            ax.fill_between(path.step, 0., path.feature_risk, color="#91bdc5", label="Feature risk")
            ax.fill_between(path.step, path.feature_risk, path.population_risk, color="#ecc88d", label="Bias risk")
            ax.plot(path.step, path.population_risk, lw=.7, color="#223343", label="Total risk")
            ax.set_ylim(bottom=0.)
            if i == 0:
                ax.set_title(f"η = {rate:.5f}")
            else:
                ax.set_xlabel("Online updates")
            if j == 0:
                ax.set_ylabel(f"Risk, δ={delta:g}")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(out/"paired_example.png", dpi=150)


def plot_checkpoints(checkpoints, out):
    fig = Figure(figsize=(12, 7.8), layout="constrained")
    FigureCanvasAgg(fig)
    rates = sorted(checkpoints.lr.unique())
    axes = fig.subplots(2, 3)
    metrics = [("first_descent_boundary","Exact descent boundary / η"), ("spectral_certificate","Sufficient rate / η"),
               ("trace_M","Weighted student trace"), ("weight_gradient_energy","Weight gradient energy"),
               ("bias_gradient_energy","Bias gradient energy"), ("population_risk","Population risk")]
    colors = ["#583076", "#00716a", "#b56022", "#3f568e"]
    for ax, (metric, label) in zip(axes.flat, metrics):
        for color, lr in zip(colors, rates):
            for delta, group in checkpoints[checkpoints.lr == lr].groupby("delta"):
                stats = group.groupby("step")[metric].agg(["median","count"])
                values = stats["median"].where(stats["count"] == N_REPS)
                if metric in ("first_descent_boundary","spectral_certificate"):
                    values = values/lr
                ax.plot(values.index, values, color=color, linestyle="-" if delta == .05 else "--",
                        marker=".", ms=3, linewidth=1)
        if metric in ("first_descent_boundary","spectral_certificate"):
            ax.axhline(1, color="gray", lw=.75)
        ax.set(yscale="log", xlabel="Checkpoint (updates)", ylabel=label, xticks=[0,64,128,192,256])
        ax.grid(axis="y", alpha=.2)
    handles = [Line2D([0],[0],color=c,label=f"η={r:.5f}") for r,c in zip(rates,colors)]
    handles.extend(Line2D([0],[0],color="black",ls=ls,label=f"δ={d:g}") for d,ls in [(.05,"-"),(.20,"--")])
    fig.legend(handles=handles, loc="outside upper center", ncol=6, frameon=False)
    fig.savefig(out/"checkpoint_diagnostics.png", dpi=150)


def plot_budgets(budgets, out):
    fig = Figure(figsize=(11, 5.9), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, sharex=True)
    for row, (delta, group) in enumerate(budgets.groupby("delta")):
        for ax, quantity in zip(axes[row], COMPONENTS):
            points = group[group.quantity == quantity].groupby("step")
            for metric, style in (("observed", "-"), ("predicted", "--")):
                values = points[metric].mean().where(points[metric].count() == 8)
                ax.plot(values.index, values, style, color="#273e69" if metric=="observed" else "#b35229",
                        label=metric.capitalize(), lw=1.4)
            ax.axhline(0, lw=.6, color="gray")
            ax.grid(axis="y", alpha=.2)
            if row==0:
                ax.set_title(quantity.capitalize()+" risk")
            if row==1:
                ax.set_xlabel("Online updates")
        axes[row,0].set_ylabel(f"Cumulative change, δ={delta:g}")
    axes[0,0].legend()
    fig.savefig(out/"cumulative_drift.png", dpi=150)


def run(source, out):
    paths = pd.read_csv(source/"trajectories.csv.gz")
    checkpoints = pd.read_csv(source/"checkpoints.csv.gz")
    steps = pd.read_csv(source/"drift_steps.csv.gz")
    out.mkdir(parents=True, exist_ok=False)
    diagnostics = path_diagnostics(paths, checkpoints)
    windows = future_windows(paths)
    budgets = drift_budgets(steps)
    diagnostics.to_csv(out/"theorem_and_potential.csv", index=False)
    windows.to_csv(out/"window_forecasts.csv", index=False)
    budgets.to_csv(out/"cumulative_drift.csv.gz", index=False, compression="gzip")
    summaries = []
    for (lr, delta), group in diagnostics.groupby(["lr","delta"]):
        for metric in ("same_state_slow_minus_fast", "avg_abs_coupling", "avg_abs_forcing", "avg_bias_noise_input"):
            summaries.append(dict(lr=lr, delta=delta, metric=metric, **summarize(group[metric], N_REPS)))
    for (lr, delta), group in windows.groupby(["lr","delta"]):
        means = group.groupby("replicate").realized_minus_frozen.agg(["mean","count"])
        summaries.append(dict(lr=lr, delta=delta, metric="window_realized_minus_frozen",
                              **summarize(means["mean"].where(means["count"]==4), N_REPS)))
    for (lr, delta, quantity), group in budgets[budgets.step == HORIZON].groupby(["lr","delta","quantity"]):
        for metric in ("observed","predicted","innovation"):
            summaries.append(dict(lr=lr, delta=delta, metric=quantity+"_sum_"+metric,
                                  **summarize(group[metric], 8)))
    pd.DataFrame(summaries).to_csv(out/"estimates.csv", index=False)
    plot_risks(paths, out)
    plot_individual(paths, out)
    plot_checkpoints(checkpoints, out)
    plot_budgets(budgets, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.input,args.output)
