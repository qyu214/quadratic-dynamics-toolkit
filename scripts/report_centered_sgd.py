"""Analyze the saved centered-SGD pilot. This command does not train models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import binomtest, t as student_t

from src.conditional_descent import _QuadraticMoments
from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.optimizer_experiments import _statistics
from src.sgd_experiments import initial_state
from src.sgd_reliability import summarize_rate


KEY = ["d", "beta", "method", "lr"]
METHODS = {"joint": ("Joint", "#875339", "-"), "centered": ("Centered", "#17636a", "-"),
           "oracle_raw": ("Oracle raw", "#6c55a0", "--")}


def initial_gradient_moments(W, lam, teacher, noise_std=0.):
    """Exact Euclidean squared signal and online gradient second moments at balanced W."""
    m = W.shape[1]
    C = np.sqrt(lam)[:, None] * W
    P = C @ C.T
    A = P/m - np.diag(lam*teacher)
    # For x = sqrt(Sigma) z, these forms are ||x||², ||Wᵀx||², and
    # <xxᵀW, Sigma W>. The residual q is centered with independent label noise.
    cross = (P*lam + lam[:, None]*P)/2
    moment = _QuadraticMoments(dict(q=A, a=np.diag(lam), p=P, l=cross), 0., noise_std**2)
    scale = (2/m)**2
    raw = scale * moment(2, "ap")
    centered = raw + scale * (moment(2)*np.trace(cross) - 2*moment(2, "l"))
    signal = np.sum(((4/m)*np.sqrt(lam)[:, None]*(A @ C))**2)
    return dict(signal_squared=signal, oracle_second=raw, centered_second=centered,
                oracle_variance=raw-signal, centered_variance=centered-signal,
                initial_feature_risk=np.sum(A*A), trace_sigma=lam.sum(), trace_sigma2=lam @ lam)


def gradient_table(runs, plan):
    records = []
    models = {(cfg["d"], cfg["beta"]): SimulationConfig(**cfg) for cfg in plan["models"]}
    for (d, beta, rep), group in runs.groupby(["d", "beta", "replicate"]):
        cfg = models[d, beta]
        W, _, sequence = initial_state(cfg, int(rep))
        saved, = group.initial_seed_sequence.unique()
        if json.loads(saved) != sequence:
            raise ValueError("Initialization seed disagrees with the saved plan")
        lam, teacher = make_diagonal_spectrum(d, beta, cfg.alpha, cfg.r)
        vals = initial_gradient_moments(W, lam, teacher, plan["noise_std"])
        np.testing.assert_allclose(group.feature_initial_risk, vals["initial_feature_risk"], rtol=2e-13)
        records.append(dict(d=d, beta=beta, replicate=rep, **vals))
    return pd.DataFrame(records)


def rate_table(runs):
    records = []
    for key, group in runs.groupby(KEY):
        for metric in ("feature", "total"):
            columns = group.filter(regex="^"+metric+"_").copy()
            columns.columns = columns.columns.str.removeprefix(metric+"_")
            for shared in ("replicate", "horizon", "complete", "numerical_failure", "nonfinite"):
                if shared not in columns:
                    columns[shared] = group[shared]
            records.append(dict(zip(KEY, key), metric=metric, **summarize_rate(columns)))
    return pd.DataFrame(records)


def welch_interval(left, right):
    """95% interval for independent mean difference. Inputs are complete finite cohorts."""
    scale = max(1., np.max(np.abs(left)), np.max(np.abs(right)))
    x, y = left/scale, right/scale
    vx, vy = np.var(x, ddof=1)/len(x), np.var(y, ddof=1)/len(y)
    difference = np.mean(x)-np.mean(y)
    if vx+vy == 0:
        return (difference*scale,)*3
    # Normalize the variance weights before squaring to obtain Welch's degrees of freedom.
    wx = vx/(vx+vy)
    df = 1/(wx**2/(len(x)-1) + (1-wx)**2/(len(y)-1))
    half = student_t.ppf(.975, df) * np.sqrt(vx+vy)
    return tuple(value*scale for value in (difference, difference-half, difference+half))


def contrast(left, right, paired):
    """Features only. Failures preclude cohort endpoint means but remain in event probabilities."""
    left, right = (a.set_index("replicate").sort_index() for a in (left, right))
    if not left.index.equals(right.index) or not left.index.is_unique or len(left) < 2:
        raise ValueError("Both cells must contain all planned replicate IDs")
    if paired and any(not left[k].equals(right[k])
                      for k in ["initial_weight_sha256", "data_seed_sequence", "noise_seed_sequence"]):
        raise ValueError("Cannot pair unmatched weights or underlying streams")
    n = len(left)
    x, y = (s.feature_success.to_numpy(dtype=int) for s in (left, right))
    if paired:
        a, b = np.count_nonzero(x>y), np.count_nonzero(x<y)
    else:
        a, b = x.sum(), y.sum()
    # Bonferroni on the two discordant probabilities (paired) or the two
    # group probabilities (independent) gives a conservative difference interval.
    ca, cb = (binomtest(int(k), n).proportion_ci(.975) for k in (a, b))
    final = (np.nan, np.nan, np.nan)
    if left.complete.all() and right.complete.all():
        l, r = (s.feature_terminal_risk.to_numpy(dtype=float) for s in (left, right))
        final = _statistics(l-r, n)[:3] if paired else welch_interval(l, r)
    return dict(paired=paired, replicates_per_cell=n, success_diff=(x-y).mean(),
                success_low=ca.low-cb.high, success_high=ca.high-cb.low,
                mean_final_F_diff=final[0], risk_low=final[1], risk_high=final[2])


def contrast_table(runs):
    cells = {key: group for key, group in runs.groupby(KEY)}
    lowest = runs.lr.min()
    records = []
    for (d, beta, method, lr), group in cells.items():
        comparisons = []
        if method == "centered":
            comparisons.extend((name, (d, beta, other, lr), True)
                               for name, other in [("centered_minus_joint", "joint"),
                                                   ("centered_minus_oracle", "oracle_raw")])
        if d == 32:
            comparisons.append(("d32_minus_d16", (16, beta, method, lr), False))
        if beta == .6:
            comparisons.append(("colored_minus_isotropic", (d, 0., method, lr), True))
        if lr != lowest:
            comparisons.append(("rate_minus_lowest", (d, beta, method, lowest), True))
        for name, reference, paired in comparisons:
            records.append(dict(d=d, beta=beta, method=method, lr=lr, contrast=name,
                                **contrast(group, cells[reference], paired)))
    return pd.DataFrame(records)


def figures(paths, rates, out):
    feature = rates[rates.metric == "feature"]
    n, = feature.n.unique()
    dims = sorted(paths.d.unique())
    betas = sorted(paths.beta.unique())
    matrix_rates = sorted(paths.lr.unique())
    fig = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(dims)*len(betas), len(matrix_rates), sharex=True, sharey=True)
    # The plotted medians are complete-cohort statistics: stop the line from the
    # first missing replicate. A vertical tick marks the last full-cohort step.
    for row, ((d, beta), group) in enumerate(paths.groupby(["d", "beta"], sort=True)):
        for col, lr in enumerate(matrix_rates):
            ax = axes[row, col]
            cell = group[group.lr == lr]
            ax.axhline(cell.rank_floor.iloc[0], color="#a0a0a0", lw=.8, ls=":")
            for method, (label, color, style) in METHODS.items():
                data = cell[cell.method == method].groupby("step").feature_risk.agg(["median", "count"])
                median = data.loc[data["count"] == n, "median"]
                if len(median):
                    ax.plot(median.index, median, color=color, ls=style, lw=1.5)
                    if median.index[-1] < paths.step.max():
                        ax.plot(median.index[-1], median.iloc[-1], "|", color=color, ms=9)
            if row == 0:
                ax.set_title(f"η = {lr:.5g}")
            if col == 0:
                ax.set_ylabel(f"d={d}, β={beta:g}\nFeature risk")
            if row == len(axes)-1:
                ax.set_xlabel("Online samples")
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=.2)
    handles = [Line2D([0],[0], color=color, ls=style, label=label)
               for label, color, style in METHODS.values()]
    fig.legend(handles=handles+[Line2D([0],[0], color="gray", ls=":", label="Rank floor")],
               loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel(f"Medians over {n} matched runs. A vertical tick marks the last update with all {n} finite.", fontsize=10)
    fig.savefig(out/"feature_paths.png", dpi=150)

    fig = Figure(figsize=(11.5, 6.6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    for ax, ((d, beta), group) in zip(axes.flat, feature.groupby(["d", "beta"])):
        for offset, (method, (label, color, style)) in enumerate(METHODS.items()):
            series = group[group.method == method].sort_values("lr")
            x = series.lr.to_numpy()+(offset-1)*.00055
            p = series.success_fraction.to_numpy()
            ax.errorbar(x, p, yerr=[p-series.success_low, series.success_high-p],
                        color=color, ls=style, marker="o", ms=4, lw=1.1, capsize=2)
        ax.set(xticks=matrix_rates, xticklabels=[f"{r:.4g}" for r in matrix_rates],
               ylim=(-.04,1.04), ylabel="Feature-progress fraction", title=f"d = {d},  β = {beta:g}")
        ax.grid(axis="y", alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Raw matrix learning rate η")
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel(f"Pointwise exact 95% binomial intervals, {n} runs per estimate. All failures count.", fontsize=10)
    fig.savefig(out/"progress.png", dpi=150)


def plot_trace_control(source, control, paths, runs, out):
    """Paired improvements and trajectories of the two equal-trace conditions."""
    plan = json.loads((control/"plan.json").read_text())
    d, n = plan["settings"]["d"], plan["replicates"]
    rates = plan["matrix_rates"]
    if plan["source_code"] != json.loads((source/"metadata.json").read_text())["code"]:
        raise ValueError("Control points to a different primary pilot revision")
    flat_paths = pd.read_csv(control/"trajectories.csv.gz")
    flat_runs = pd.read_csv(control/"runs.csv")
    primary = paths[(paths.d == d) & (paths.method == "centered")]
    decaying = runs[(runs.d == d) & (runs.method == "centered") & (runs.beta == .6)]
    fig = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(rates), sharey=True)
    gains = []
    for ax, lr in zip(axes, rates):
        flat, colored = (group[group.lr == lr].set_index("replicate").sort_index()
                         for group in (flat_runs, decaying))
        if len(flat) != n or not flat.index.equals(colored.index) or any(
            not flat[key].equals(colored[key])
            for key in ["initial_weight_sha256", "data_seed_sequence", "noise_seed_sequence"]
        ):
            raise ValueError("Mismatched replicates in the equal-trace comparison")
        x, y = (g.feature_initial_risk-g.feature_terminal_risk for g in (flat, colored))
        mean, low, high, _ = _statistics((x-y).dropna(), n)
        gains.append(dict(lr=lr, replicates=n, flat_mean_gain=_statistics(x.dropna(), n)[0],
                          decaying_mean_gain=_statistics(y.dropna(), n)[0],
                          flat_minus_decaying_gain=mean, low=low, high=high))
        for label, group, color in [("Unit isotropic", primary[primary.beta == 0], "#875339"),
                                   ("Isotropic, matched trace", flat_paths, "#426487"),
                                   ("Decaying spectrum", primary[primary.beta == .6], "#17636a")]:
            data = group[group.lr == lr].groupby("step").feature_risk.agg(["median","count"])
            median = data.loc[data["count"] == n, "median"]
            ax.plot(median.index, median, color=color, label=label, lw=1.6)
            if len(median) and median.index[-1] < plan["horizon"]:
                ax.plot(median.index[-1], median.iloc[-1], "|", color=color, ms=9)
        ax.set(xlabel="Online samples", title=f"η = {lr:g}")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Median feature risk")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel(f"Centered SGD at d={d}. A tick marks the last update with all {n} replicates finite.", fontsize=10)
    fig.savefig(out/"trace_control.png", dpi=150)
    pd.DataFrame(gains).to_csv(out/"matched_trace_gains.csv", index=False)


def run(source, out, trace_control=None):
    meta = json.loads((source/"metadata.json").read_text())
    plan = json.loads((source/"plan.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("Analysis requires a complete pilot bundle, including failed paths")
    group_values = {"lr": float, "beta": float}
    runs = pd.read_csv(source/"runs.csv", converters=group_values)
    paths = pd.read_csv(source/"trajectories.csv.gz", converters=group_values)
    expected = {(cfg["d"], cfg["beta"], method, rate, rep)
                for cfg in plan["models"] for method in plan["methods"]
                for rate in plan["matrix_rates"] for rep in range(plan["replicates"])}
    observed = set(runs[KEY+["replicate"]].itertuples(index=False, name=None))
    if observed != expected or len(runs) != len(expected) or len(paths) != meta["finite_state_rows"]:
        raise ValueError("Saved rows do not cover the planned cohort")
    rates = rate_table(runs)
    contrasts = contrast_table(runs)
    gradients = gradient_table(runs, plan)
    out.mkdir(parents=True, exist_ok=False)
    rates.to_csv(out/"rates.csv", index=False)
    contrasts.to_csv(out/"contrasts.csv", index=False)
    gradients.to_csv(out/"initial_gradient_moments.csv", index=False)
    figures(paths, rates, out)
    if trace_control is not None:
        plot_trace_control(source, trace_control, paths, runs, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-control", type=Path, help="Include a saved matched-trace control")
    args = parser.parse_args()
    run(args.input, args.output, args.trace_control)
