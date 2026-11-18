"""Render the bounded mechanism pilot from its saved tables, without simulation."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


COLORS = ("#007681", "#ae490b")


def quantiles(frame, x, field, n):
    grouped = frame.groupby(x)[field]
    values = grouped.quantile([.25, .5, .75]).unstack()
    return values.where(grouped.count().eq(n), axis=0)


def line(ax, frame, x, field, n, label, color, *, marker=None, dashed=False):
    q = quantiles(frame, x, field, n)
    ax.plot(q.index, q[.5], label=label, color=color, ls="--" if dashed else "-", marker=marker, ms=4)
    if not dashed:
        ax.fill_between(q.index, q[.25], q[.75], color=color, alpha=.13)


def figures(bundle, output):
    design = json.loads((bundle/"design.json").read_text())
    paths = pd.read_csv(bundle/"paths.csv")
    checkpoints = pd.read_csv(bundle/"checkpoints.csv")
    pairs = pd.read_csv(bundle/"padding_pairs.csv")
    n = design["replicates"]
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained", sharey="row")
    for (init, name), row in zip([("head_supported","Head-supported start"),
                                  ("standard_gaussian","Standard Gaussian start")], axes):
        cohort = paths[(paths.initialization == init) & (paths.spectrum == "spike")]
        for (eta, color) in zip(design["raw_rates"], COLORS):
            sample = cohort[(cohort.eta == eta) & (cohort.step <= design["budget"])]
            clock = cohort[(cohort.eta == eta) & (cohort.gf_time <= design["gf_time"])]
            label = f"SGD η = {eta:g}"
            line(row[0], clock, "gf_time", "feature_risk", n, label, color)
            line(row[1], sample, "step", "feature_risk", n, label, color)
            line(row[1], sample, "step", "gf_risk", n, f"GF for η = {eta:g}", color, dashed=True)
        union = cohort[cohort.gf_time <= design["gf_time"]].drop_duplicates(["replicate","gf_time"])
        line(row[0], union, "gf_time", "gf_risk", n, "Matched GF", "#333333", dashed=True)
        row[0].set(title=name, xlabel="Toolkit GF time   t = kη / m", ylabel="Feature risk")
        row[1].set(title=name, xlabel="Online samples   k")
    for ax in axes.flat:
        ax.grid(alpha=.17)
        ax.legend(fontsize=8)
    fig.suptitle(f"SGD and population GF on the spike spectrum\nMedian and middle 50% of {n} paired paths")
    fig.savefig(output/"matched_tracking.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), layout="constrained", sharex="col", sharey="row")
    fixed = checkpoints[(checkpoints.initialization == "head_supported") & (checkpoints.step <= design["budget"])]
    for col, eta in enumerate(design["raw_rates"]):
        top, bottom = axes[:, col]
        for name, color in (("head", COLORS[0]), ("spike", COLORS[1])):
            group = fixed[(fixed.spectrum == name) & (fixed.eta == eta)]
            line(top, group, "step", "descent_boundary", n, name.capitalize(), color, marker="o")
        top.axhline(eta, ls=":", color="#333333", label="SGD rate")
        top.set(title=f"Raw matrix rate η = {eta:g}", ylabel="Local descent boundary")
        group = pairs[(pairs.initialization == "head_supported") & (pairs.spectrum == "spike") &
                      (pairs.eta == eta) & (pairs.step <= design["budget"])]
        for field, label, color in (("padded_minus_head", "Full paired risk difference", "#553876"),
                                    ("tail_risk", "Cross and tail blocks", COLORS[1]),
                                    ("head_block_difference", "Change in head block", COLORS[0])):
            line(bottom, group, "step", field, n, label, color)
        bottom.axhline(0, color=".45", lw=.7)
        bottom.set(xlabel="Online samples   k", ylabel="Paired risk contributions")
        bottom.set_yscale("symlog", linthresh=.001)
    for ax in axes.flat:
        ax.grid(alpha=.17)
        ax.legend(fontsize=8)
    fig.suptitle("How zero padding changes SGD after the first update\n"
                 "Medians and interquartile ranges across paired samples")
    fig.savefig(output/"padding_progress.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    figures(args.bundle, args.output)
