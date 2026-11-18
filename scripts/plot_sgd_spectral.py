"""Figures from saved spectral-study results only; never calls either solver."""
from pathlib import Path
from itertools import cycle

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

from src.experiments import _code_version, _save_json


COLORS = ("#0072B2", "#D55E00", "#009E73")


def figure(shape, size):
    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(*shape, squeeze=False)


def save(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output/f"{name}.{extension}", dpi=160)
    fig.clear()


def curves(study, summary, output, protocol, logarithmic):
    dims = sorted({m.d for m in study.models})
    h = sorted(study.spec["learning_rates"])[len(study.spec["learning_rates"])//2]
    batch = sorted(study.spec["batch_sizes"])[len(study.spec["batch_sizes"])//2]
    selected = summary[(summary.protocol == protocol) & (summary.learning_rate == h) & (summary.batch_size == batch)]
    fig, axes = figure((len(dims), 2), (12, 3.2*len(dims)))
    for row, d in enumerate(dims):
        for color, beta in zip(cycle(COLORS), study.constraint.beta_values):
            g = selected[(selected.d == d) & (selected.beta == beta)].sort_values("progress")
            x = g.progress.to_numpy()
            for col, metric in enumerate(("population_risk", "gap_to_floor")):
                ax = axes[row, col]
                mean, ref = g[metric+"_mean"].to_numpy(), g["gf_"+metric+"_mean"].to_numpy()
                low, high = g[metric+"_ci95_low"].to_numpy(), g[metric+"_ci95_high"].to_numpy()
                visible = np.isfinite(mean) & ((x > 0) & (mean > 0) if logarithmic else True)
                reference = np.isfinite(ref) & ((x > 0) & (ref > 0) if logarithmic else True)
                ax.plot(x, np.where(visible, mean, np.nan), color=color, label=f"β={beta:g} SGD", linewidth=1.7)
                ax.plot(x, np.where(reference, ref, np.nan), color=color, linestyle="--", label=f"β={beta:g} GF guide", linewidth=1.2)
                interval = visible & np.isfinite(low) & np.isfinite(high)
                if logarithmic:
                    interval &= low > 0
                ax.fill_between(x, low, high, where=interval, color=color, alpha=.15)
        for col, metric in enumerate(("Population excess risk", "Risk minus rank floor")):
            ax = axes[row, col]
            floor = float(selected[selected.d == d].rank_floor.iloc[0]) if col == 0 else 0.
            if floor > 0 or not logarithmic:
                ax.axhline(floor, color="#555555", linestyle=":", linewidth=1)
            if logarithmic:
                ax.set(xscale="log", yscale="log")
                ax.xaxis.set_minor_formatter(NullFormatter())
                if protocol == "fixed_budget":
                    ax.xaxis.set_major_locator(LogLocator(base=2))
                    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                    ax.tick_params(axis="x", labelsize=9)
            ax.set(title=f"d={d} · {metric}", xlabel="GF time t = k h" if protocol == "fixed_time" else "SGD samples consumed N = k × batch", ylabel=metric)
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7, ncol=2)
    heading = "Fixed GF time" if protocol == "fixed_time" else "Fixed sample budget"
    fig.suptitle(f"{heading} · α+β={study.constraint.c:g} · h={h:g}, batch={batch} · {study.spec['replicates']} paired replicates")
    caption = "Shading: pointwise 95% t intervals for SGD; dotted: capacity floor."
    if protocol == "fixed_budget":
        caption += " Dashed GF is evaluated at hN/batch; GF has no sampling cost."
    else:
        caption += " Dashed: GF from the identical initialization."
    fig.supxlabel(caption, fontsize=8)
    save(fig, output, f"{protocol}_curves_{'loglog' if logarithmic else 'linear'}")


def endpoints(study, table, output, protocol, metric):
    dims = sorted({m.d for m in study.models})
    betas = study.constraint.beta_values
    fig, axes = figure((len(dims), len(betas)), (12, 3.1*len(dims)))
    for i, d in enumerate(dims):
        for j, beta in enumerate(betas):
            ax = axes[i, j]
            for color, batch in zip(cycle(COLORS), sorted(study.spec["batch_sizes"])):
                g = table[(table.protocol == protocol) & (table.d == d) & (table.beta == beta) & (table.batch_size == batch)].sort_values("learning_rate")
                mean = g[metric+"_mean"].to_numpy()
                low, high = g[metric+"_ci95_low"].to_numpy(), g[metric+"_ci95_high"].to_numpy()
                ax.errorbar(g.learning_rate, mean, yerr=np.array([mean-low, high-mean]), color=color,
                            marker="o", capsize=2, linewidth=1.3, label=f"batch={batch}")
                if metric == "gap_to_floor":
                    ax.plot(g.learning_rate, g.gf_gap_to_floor_mean, linestyle="--", color=color, linewidth=.9)
            ax.set_xscale("log")
            ticks = sorted(study.spec["learning_rates"])
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set(title=f"d={d}, β={beta:g}", xlabel="GF time increment h",
                   ylabel={"gap_to_floor": "Endpoint gap above floor", "risk_error": "Paired SGD − GF risk",
                           "risk_rmse": "Per-run trajectory risk RMSE"}[metric])
            if metric == "risk_error":
                ax.axhline(0, color="black", linewidth=.8)
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    horizon = f"T={study.spec['fixed_time']:g}" if protocol == "fixed_time" else f"N={study.spec['sample_budget']:,} samples"
    fig.suptitle(f"{'Fixed GF time' if protocol == 'fixed_time' else 'Fixed sample budget'} · {horizon} · α+β={study.constraint.c:g}")
    note = "Error bars: pointwise 95% t intervals across paired replicates."
    if metric == "risk_rmse":
        note += " RMS over saved observations including t=0."
    if metric == "gap_to_floor":
        note += " Dashed: GF drift guides at the corresponding time."
    if protocol == "fixed_budget":
        note += " Endpoint time hN/batch differs across settings."
    fig.supxlabel(note, fontsize=8)
    save(fig, output, f"{protocol}_endpoints_{metric}")


def stability_figures(study, probabilities, output):
    s = study.spec["stability"]
    data = probabilities[probabilities.explosion_factor == s["explosion_factor"]]
    dims, betas = sorted({m.d for m in study.models}), study.constraint.beta_values
    hs, batches = sorted(s["learning_rates"]), sorted(s["batch_sizes"])
    for checkpoint in (s["checkpoints"][0], s["checkpoints"][-1]):
        fig, axes = figure((len(dims), len(betas)), (13, 3*len(dims)))
        for i, d in enumerate(dims):
            for j, beta in enumerate(betas):
                subset = data[(data.d == d) & (data.beta == beta) & (data.checkpoint == checkpoint)]
                matrices = {status: subset[subset.status == status].pivot(index="batch_size", columns="learning_rate", values="count").reindex(index=batches, columns=hs)
                            for status in ("exploding_finite", "nonfinite")}
                rate = (matrices["exploding_finite"]+matrices["nonfinite"])/s["replicates"]
                ax = axes[i, j]
                ax.imshow(rate, vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")
                for r in range(len(batches)):
                    for c in range(len(hs)):
                        ax.text(c, r, f"{int(matrices['exploding_finite'].iloc[r,c])}/{int(matrices['nonfinite'].iloc[r,c])}",
                                fontsize=6.5, ha="center", va="center", color="white" if rate.iloc[r,c] > .5 else "black")
                ax.set_xticks(range(len(hs)), [f"{h:g}" for h in hs], rotation=45)
                ax.set_yticks(range(len(batches)), [str(b) for b in batches])
                ax.set(title=f"d={d}, β={beta:g}", xlabel="GF time increment h", ylabel="Batch size")
        fig.suptitle(f"Stability after {checkpoint} updates · cells: exploding-finite / nonfinite counts out of {s['replicates']}")
        fig.supxlabel(f"Color: fraction outside bounded-finite category. Explosion: peak risk > {s['explosion_factor']:g} × max(1, initial risk). GF time = {checkpoint}h varies with h.", fontsize=8)
        save(fig, output, f"stability_counts_step_{checkpoint}")
    representative_batch = 32 if 32 in batches else batches[len(batches)//2]
    fig, axes = figure((len(dims), len(betas)), (12, 3*len(dims)))
    for i, d in enumerate(dims):
        for j, beta in enumerate(betas):
            ax = axes[i, j]
            for status, color, label in (("stable_observed", "#009E73", "bounded finite"),
                                         ("exploding_finite", "#E69F00", "exploding finite"), ("nonfinite", "#D55E00", "nonfinite")):
                g = data[(data.d == d) & (data.beta == beta) & (data.checkpoint == s["steps"]) &
                         (data.batch_size == representative_batch) & (data.status == status)].sort_values("learning_rate")
                ax.plot(g.learning_rate, g.probability, "o-", color=color, markersize=3, label=label)
                ax.fill_between(g.learning_rate, g.wilson95_low, g.wilson95_high, color=color, alpha=.12)
            ax.axvline(2*study.models[0].delta, color="gray", linestyle=":")
            ax.set(title=f"d={d}, β={beta:g}", xlabel="GF time increment h", ylabel="Observed fraction", ylim=(-.02, 1.02))
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Stability categories · {s['steps']} updates · batch={representative_batch} · {s['replicates']} replicates")
    fig.supxlabel("Shading: marginal 95% Wilson intervals. Vertical dotted: bias-only h=2δ bound, not a sufficient stability condition.", fontsize=8)
    save(fig, output, "stability_probabilities")


def plot_study(study, output):
    output = Path(output)
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    summary = pd.read_csv(output/"summary.csv.gz")
    endpoint_table = pd.read_csv(output/"endpoint_summary.csv")
    errors = pd.read_csv(output/"trajectory_error_summary.csv")
    for protocol in ("fixed_time", "fixed_budget"):
        for logarithmic in (False, True):
            curves(study, summary, figures, protocol, logarithmic)
        for metric in ("gap_to_floor", "risk_error"):
            endpoints(study, endpoint_table, figures, protocol, metric)
        endpoints(study, errors, figures, protocol, "risk_rmse")
    stability_figures(study, pd.read_csv(output/"stability_probabilities.csv.gz"), figures)
    pilot = pd.read_csv(output/"pilot_summary.csv")
    actual = pd.read_csv(output/"runtime_actual_vs_pilot.csv")
    fig, axes = figure((1, 2), (10, 4.5))
    for color, batch in zip(cycle(COLORS), sorted(study.spec["batch_sizes"])):
        g = pilot[pilot.batch_size == batch].sort_values("d")
        axes[0, 0].plot(g.d, g.median_seconds_per_update*1e6, "o-", color=color, label=f"batch={batch}")
    axes[0, 0].set(xlabel="Dimension d", ylabel="Pilot microseconds / update", title=f"Pilot medians of {study.spec['pilot_repeats']} repeats")
    for color, protocol in zip(COLORS, ("fixed_time", "fixed_budget")):
        g = actual[actual.protocol == protocol].sort_values("d")
        axes[0, 1].plot(g.d, g.sgd_seconds, "o-", color=color, label=protocol+" actual")
        axes[0, 1].plot(g.d, g.projected_sgd_seconds, "--", color=color, label=protocol+" pilot projection")
    axes[0, 1].set(xlabel="Dimension d", ylabel="SGD seconds, all beta/rate/batch/replicates", title="Full comparison work vs pilot")
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle("Serial execution, one BLAS thread; local runtime evidence")
    save(fig, figures, "runtime")
    _save_json(output/"figure_metadata.json", dict(code=_code_version(), note="Generated only from saved summary/benchmark data; no simulations rerun"))
