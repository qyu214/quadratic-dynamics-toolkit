"""Create the compact report figure from saved fixed-budget SGD results."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_report(results):
    results = Path(results)
    summary = pd.read_csv(results / "summary.csv")
    frozen = json.loads((results / "frozen_selection.json").read_text())
    output = results / "figures"
    output.mkdir(exist_ok=True)
    with plt.rc_context({"font.size": 12, "axes.labelsize": 11, "legend.fontsize": 10,
                         "xtick.labelsize": 10, "ytick.labelsize": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.7))
        fig.subplots_adjust(left=.075, right=.99, bottom=.30, top=.88, wspace=.27)
        for ax in axes:
            for stage, label, color, marker in (("main", "Main grid (32 runs)", "#1b6194", "o"),
                                                ("validation", "Independent validation (32 runs)", "#b66d2a", "s")):
                frame = summary[(summary.stage == stage) & summary.mean_risk.notna()].sort_values("learning_rate")
                if ax is axes[1]:
                    frame = frame[frame.learning_rate.between(.04, .065)]
                ax.errorbar(frame.learning_rate, frame.mean_risk,
                            yerr=np.array([frame.mean_risk-frame.ci_low, frame.ci_high-frame.mean_risk]),
                            fmt=marker+"-", ms=3.3, lw=1.2, capsize=2, color=color, label=label)
            ax.axvline(frozen["selected_rate"], color=".45", ls=":", lw=1)
            ax.grid(alpha=.15)
            ax.set(xlabel="Learning rate h", ylabel="Final population risk")
        main = summary[summary.stage == "main"]
        axes[0].axhline(main.rank_floor.iloc[0], ls="--", lw=1, color="#66824e", label="Rank floor")
        axes[0].set(title="Fixed N = 65,536: full learning-rate curve", xscale="log", yscale="log",
                    xlim=(.0008, .115), ylim=(.07, 6))
        failed = main[main.n_completed < main.n]
        for _, row in failed.iterrows():
            axes[0].scatter([row.learning_rate], [.96], transform=axes[0].get_xaxis_transform(),
                            marker="x", color="#a1262e", s=30, clip_on=False)
            axes[0].annotate(f"h={row.learning_rate:g}: {int(row.n_nonfinite)}/{int(row.n)} nonfinite",
                             xy=(row.learning_rate, .96), xycoords=axes[0].get_xaxis_transform(),
                             xytext=(-9, -2), textcoords="offset points", ha="right", va="top",
                             color="#a1262e", fontsize=10)
        axes[1].set(title="Low-risk region (pointwise 95% CIs)", xlim=(.0385, .0665),
                    xticks=[.04, .045, .05, .055, .06, .065])
        axes[1].tick_params(axis="x", labelsize=9)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
                   bbox_to_anchor=(.5, -.025), columnspacing=1.7)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"report_learning_rate.{extension}", dpi=240)
        plt.close(fig)
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "command": f"python -m scripts.plot_fixed_budget_primary {results}",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "data_sha256": {p: hashlib.sha256((results/p).read_bytes()).hexdigest()
                                for p in ("summary.csv", "frozen_selection.json")},
                "scope": "Plotting saved summaries; no simulations were run."}
    (output / "plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(plot_report(parser.parse_args().results))
