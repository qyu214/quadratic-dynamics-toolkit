"""Reproduce the staged Optimizer Explorer comparison and its saved figures."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.optimizer_experiments import run_experiment


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"results/centered_sgd_pilot"
STUDY = ROOT/"results/optimizer_centering_study"
ALGORITHMS = {"sgd": "SGD", "momentum": "Momentum SGD", "polar": "Exact polar", "muon": "Polynomial Muon"}
RATES = {"sgd": (.008,.016,.032), "momentum": (.001,.004,.016),
         "polar": (.008,.032,.128), "muon": (.008,.032,.128)}
ARMS = {
    "Trainable, random": ("trainable_bias", "normal", "#8d5538", "-"),
    "Trainable, balanced": ("trainable_bias", "balanced", "#b78018", "--"),
    "Exact centering": ("exact_centering", None, "#116670", "-"),
    "Oracle recentered": ("oracle_recentered", None, "#704687", ":"),
}


def experiment(checkpoint):
    rates = {"sgd": (.016,.032)} if checkpoint else RATES
    entries = []
    for algorithm, grid in rates.items():
        for rate in grid:
            for arm, (mode, initialization, _, _) in ARMS.items():
                entry = dict(label=f"{ALGORITHMS[algorithm]} | {arm} | η={rate:g}",
                             algorithm=algorithm, lr=rate, batch_size=1, centering_mode=mode)
                if initialization:
                    entry.update(bias_initialization=initialization, bias_rule="sgd",
                                 bias_lr=rate*20 if checkpoint else .02)
                if algorithm != "sgd":
                    entry.update(momentum=.9, nesterov=True)
                entries.append(entry)
    return dict(study_id="sgd_checkpoint" if checkpoint else "four_optimizer_comparison",
                model=dict(d=16, r=8, rs=4, beta=0., alpha=.7, initialization_std="paper",
                           bias_initialization="normal", seed=67101 if checkpoint else 69101,
                           replicates=4 if checkpoint else 8),
                protocol="samples", budget=128, data_seed=67102 if checkpoint else 69102,
                noise_std=0., save_every=1 if checkpoint else 8, optimizers=entries)


def check_checkpoint(folder):
    config = json.loads((folder/"config.json").read_text())
    if config != experiment(True):
        raise ValueError("Expected the prespecified SGD checkpoint configuration")
    raw = pd.read_csv(folder/"trajectories.csv")
    runs = pd.read_csv(folder/"runs.csv")
    archived = pd.read_csv(ARCHIVE/"trajectories.csv.gz")
    archived = archived[(archived.d == 16) & (archived.beta == 0) & (archived.replicate < 4) &
                        (archived.step <= 128) & archived.lr.isin([.016, .032])]
    ref_methods = {"trainable_bias": "joint", "exact_centering": "centered", "oracle_recentered": "oracle_raw"}
    if len(runs) != 32:
        raise ValueError("SGD checkpoint has an incomplete run table")
    for col in ("initial_weight_sha256", "initial_seed_sequence", "data_seed_sequence", "noise_seed_sequence"):
        if not runs.groupby("replicate")[col].nunique().eq(1).all():
            raise ValueError(f"Unmatched checkpoint {col}")
    discrepancy = {k: 0. for k in ("population_risk", "bias_mismatch", "feature_risk")}
    checked = 0
    npaths = 0
    for summary in runs.itertuples():
        path = raw[(raw.label == summary.label) & (raw.replicate == summary.replicate)]
        np.testing.assert_allclose(path.population_risk, path.feature_risk+path.bias_risk, rtol=5e-13, atol=1e-15)
        np.testing.assert_allclose(.5*path.bias_mismatch**2, path.bias_risk, rtol=5e-13, atol=1e-15)
        if summary.centering_mode != "trainable_bias":
            assert path.bias.isna().all() and path.bias_mismatch.eq(0).all()
        if summary.bias_initialization == "balanced":
            assert abs(path.iloc[0].bias_mismatch) < 1e-15 and path.bias.notna().all()
            continue
        reference = archived[(archived.method == ref_methods[summary.centering_mode]) &
                             (archived.replicate == summary.replicate) & (archived.lr == summary.lr)]
        np.testing.assert_array_equal(path.step.to_numpy(), reference.step.to_numpy())
        for field in discrepancy:
            actual, expected = path[field].to_numpy(), reference[field].to_numpy()
            np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=2e-15)
            discrepancy[field] = max(discrepancy[field], float(np.max(np.abs(actual-expected))))
        npaths += 1
        checked += len(reference)
    return dict(paired_paths=len(runs), archived_paths_checked=npaths, archived_states_checked=checked,
                maximum_absolute_discrepancy=discrepancy, status_counts=runs.status.value_counts().to_dict())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def study(root, checkpoint):
    spec = experiment(checkpoint)
    if not checkpoint:
        # Recheck actual inputs and observations even when the saved check JSON exists.
        check_checkpoint(root/"sgd_checkpoint")
    started = perf_counter()
    folder = run_experiment(spec, root/spec["study_id"])
    elapsed = perf_counter()-started
    if checkpoint:
        checks = check_checkpoint(folder)
        save_json(root/"checkpoint_validation.json", dict(**checks, runtime_seconds=elapsed))
    else:
        summary = pd.read_csv(folder/"runs.csv")
        if len(summary) != len(spec["optimizers"])*spec["model"]["replicates"]:
            raise ValueError("Comparison has a missing condition or replicate")
        for col in ("initial_weight_sha256", "initial_seed_sequence", "data_seed_sequence", "noise_seed_sequence"):
            if not summary.groupby("replicate")[col].nunique().eq(1).all():
                raise ValueError(f"Unmatched comparison {col}")
        save_json(root/"comparison_validation.json", dict(paths=len(summary), runtime_seconds=elapsed,
                  status_counts=summary.status.value_counts().to_dict(), paired_replicates=summary.replicate.nunique()))
    print(folder)


def analyze(root):
    folder = root/"four_optimizer_comparison"
    summary = pd.read_csv(folder/"summary.csv")
    runs = pd.read_csv(folder/"runs.csv")
    endpoint = summary.sort_values("step").groupby("label").tail(1).set_index("label")
    records = []
    for cfg in experiment(False)["optimizers"]:
        label = cfg["label"]
        row = endpoint.loc[label]
        paths = runs[runs.label == label]
        _, arm, _ = label.split(" | ")
        result = dict(algorithm=cfg["algorithm"], arm=arm, lr=cfg["lr"], planned=int(row.n_planned),
                      completed=int(row.n_available), status_bounded=int(paths.status.eq("bounded_finite").sum()),
                      finite_excursions=int(paths.status.eq("exploding_finite").sum()),
                      nonfinite=int(paths.status.eq("nonfinite").sum()),
                      numerical_failures=int(paths.status.eq("numerical_failure").sum()))
        for metric in ("population_risk","feature_risk","bias_risk"):
            for suffix in ("mean","low","high"):
                result[metric+"_"+suffix] = row[metric+"_"+suffix]
        records.append(result)
    scores = pd.DataFrame(records)
    scores.to_csv(root/"condition_scores.csv", index=False)

    fig = Figure(figsize=(13, 7.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 4, sharex=True, sharey="row")
    for col, (algorithm, title) in enumerate(ALGORITHMS.items()):
        rate = RATES[algorithm][1]
        for arm, (_, _, color, style) in ARMS.items():
            label = f"{title} | {arm} | η={rate:g}"
            path = summary[summary.label == label]
            for row, (field, ylabel) in enumerate([("population_risk","Total risk"), ("feature_risk","Feature risk"),
                                                 ("bias_risk","Bias error ½e²")]):
                ax = axes[row,col]
                ax.plot(path.samples, path[field+"_mean"], color=color, ls=style, lw=1.65, label=arm)
                if col == 0:
                    ax.set_ylabel(ylabel)
        axes[0,col].set_title(f"{title}, η={rate:g}")
        axes[2,col].set_xlabel("Fresh samples")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Eight paired replicates per mean. Structural centering enforces zero bias error at every step.", fontsize=10)
    fig.savefig(root/"centering_curves.png", dpi=150)

    fig = Figure(figsize=(13, 5.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 4, sharex="col")
    for col, (algorithm, title) in enumerate(ALGORITHMS.items()):
        for arm, (_, _, color, style) in ARMS.items():
            cell = scores[(scores.algorithm == algorithm) & (scores.arm == arm)].sort_values("lr")
            axes[0,col].plot(cell.lr, cell.feature_risk_mean, ls=style, color=color, marker="o", ms=4, label=arm)
            axes[1,col].plot(cell.lr, cell.status_bounded/cell.planned, ls=style, color=color, marker="o", ms=4)
        axes[0,col].set_title(title)
        risks = scores.loc[scores.algorithm == algorithm, "feature_risk_mean"].dropna()
        if len(risks) and risks.min() > 0 and risks.max()/risks.min() > 30:
            axes[0,col].set_yscale("log")
        axes[1,col].set(xlabel="Matrix learning rate", xscale="log", xticks=RATES[algorithm],
                        xticklabels=[f"{r:g}" for r in RATES[algorithm]], ylim=(-.06,1.06))
        axes[1,col].minorticks_off()
    axes[0,0].set_ylabel("Mean final feature risk")
    axes[1,0].set_ylabel("Bounded finite fraction")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Risk scales vary by optimizer. Means require eight endpoints. Stability counts all eight replicates.", fontsize=10)
    fig.savefig(root/"centering_sensitivity.png", dpi=150)


def verify_replays(root):
    """Replay published configurations; clocks depend on the machine and run."""
    checks = {}
    legacy = ROOT/"results/optimizer_pilot/heldout_d16_beta0.35"
    with TemporaryDirectory() as tmp:
        for original in (legacy, root/"sgd_checkpoint", root/"four_optimizer_comparison"):
            config = json.loads((original/"resolved_config.json").read_text())
            replay = run_experiment(config, Path(tmp)/original.name)
            tables = ("trajectories", "runs") if original == legacy else (
                "trajectories", "runs", "summary", "paired_endpoints")
            sizes = {}
            for name in tables:
                old, new = (pd.read_csv(path/(name+".csv")) for path in (original, replay))
                if name == "paired_endpoints":
                    old, new = (frame[frame.metric != "elapsed_seconds"].reset_index(drop=True)
                                for frame in (old, new))
                columns = [col for col in old if not col.startswith("elapsed_seconds")]
                pd.testing.assert_frame_equal(old[columns], new[columns], check_exact=True)
                sizes[name] = len(old)
            checks[original.name] = sizes
    save_json(root/"replay_validation.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["checkpoint","compare","analyze","replay"])
    parser.add_argument("--root", type=Path, default=STUDY)
    args = parser.parse_args()
    if args.stage == "analyze":
        analyze(args.root)
    elif args.stage == "replay":
        verify_replays(args.root)
    else:
        study(args.root, args.stage == "checkpoint")
