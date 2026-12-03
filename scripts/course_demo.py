"""Small fixed-sample-budget course entry point; reuse the existing SGD/GF backend."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
import scipy

from src.comparison import summarize_results
from src.experiment_config import positive_integer
from src.experiments import _code_version, _save_json
from src.sgd import SGDStabilityError
from src.sgd_experiments import SGDExperimentConfig, paired_errors, simulate_sgd_experiment


def resolve(spec):
    """Validate all candidates before allocating outputs or running a solver."""
    fields = {"study_id", "model", "learning_rates", "batch_size", "sample_budget",
              "save_every", "sgd_seed", "noise_std"}
    if not isinstance(spec, dict) or set(spec) - fields:
        raise ValueError("Unexpected course-demo configuration field")
    for name in ("batch_size", "sample_budget", "save_every"):
        positive_integer(name, spec.get(name))
    batch, budget = spec["batch_size"], spec["sample_budget"]
    if budget % batch:
        raise ValueError("sample_budget must be divisible by batch_size; no rounding is used")
    rates = spec.get("learning_rates")
    if not isinstance(rates, list) or not rates:
        raise ValueError("learning_rates must be a nonempty list")
    experiments = []
    for rate in rates:
        experiments.append(SGDExperimentConfig.from_dict({
            "study_id": spec.get("study_id", "sgd_course_demo"),
            "model": spec.get("model", {}),
            "sgd": [{"label": f"h={rate}", "learning_rate": rate,
                     "batch_size": batch, "steps": budget // batch,
                     "save_every": spec["save_every"],
                     "seed": spec.get("sgd_seed", 90210),
                     "noise_std": spec.get("noise_std", 0.0)}],
        }))
    normalized_rates = [e.conditions[0].config.learning_rate for e in experiments]
    if len(set(normalized_rates)) != len(normalized_rates):
        raise ValueError("Duplicate learning rates; increase model.replicates instead")
    return experiments


def plot_results(summary, endpoints, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.2, 5.0), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for h, group in summary.groupby("learning_rate", sort=False):
        group = group.sort_values("samples_processed")
        x = group.samples_processed.to_numpy()
        line, = ax.plot(x, group.mean_gap_to_floor, label=f"h={h:g}", linewidth=2)
        lo, hi = group.ci95_gap_low.to_numpy(), group.ci95_gap_high.to_numpy()
        ax.fill_between(x, lo, hi, where=np.isfinite(lo) & np.isfinite(hi),
                        color=line.get_color(), alpha=.15)
    ax.set(xlabel="Fresh samples processed", ylabel="Population risk minus rank floor",
           title="SGD under a fixed sample budget")
    ax.grid(alpha=.2)
    ax.legend()
    fig.supxlabel("Pointwise 95% t intervals across independent replicates, when defined", fontsize=9)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"learning_curves.{extension}", dpi=180)
    fig.clear()

    fig = Figure(figsize=(7.2, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    x = np.arange(len(endpoints))
    y = endpoints.mean_gap_to_floor.to_numpy()
    ax.bar(x, y, color="#176A91", width=.6)
    lo, hi = endpoints.ci95_gap_low.to_numpy(), endpoints.ci95_gap_high.to_numpy()
    valid = np.isfinite(lo) & np.isfinite(hi)
    if valid.any():
        ax.errorbar(x[valid], y[valid], yerr=np.array([y[valid]-lo[valid], hi[valid]-y[valid]]),
                    fmt="none", color="#00274C", capsize=5)
    ax.set(xticks=x, xticklabels=[f"h={h:g}" for h in endpoints.learning_rate],
           ylabel="Mean population risk minus rank floor", title="Endpoint comparison at equal sample cost")
    fig.supxlabel("Pointwise intervals; candidate search is not included in the per-run budget", fontsize=9)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"endpoint_comparison.{extension}", dpi=180)
    fig.clear()


def run(spec, output=None):
    experiments = resolve(spec)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(output) if output else Path("results/course_demo") / stamp
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output / "config.json", spec)
    _save_json(output / "resolved_conditions.json", [e.to_dict() for e in experiments])
    root = Path(__file__).resolve().parents[1]
    source_paths = ["scripts/course_demo.py", "src/sgd.py", "src/sgd_experiments.py",
                    "src/dgps.py", "src/experiment_config.py", "src/comparison.py",
                    "src/metrics.py", "src/risk.py", "src/methods_optimized.py"]
    metadata = {
        "status": "running", "created_utc": stamp, "code": _code_version(),
        "source_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in source_paths},
        "protocol": "fixed fresh-sample budget for every SGD candidate and replicate",
        "sample_budget": spec["sample_budget"], "batch_size": spec["batch_size"],
        "updates_per_run": spec["sample_budget"] // spec["batch_size"],
        "sgd_trajectories": len(experiments) * experiments[0].model.replicates,
        "gf_role": "reference at t=updates*h; GF is not assigned a sample cost",
        "pairing": "same initialization and mini-batch RNG seeds within replicate; replicates independent",
        "uncertainty": "pointwise 95% t intervals; not simultaneous or search-adjusted",
        "environment": dict(python=platform.python_version(), platform=platform.platform(),
                            numpy=np.__version__, scipy=scipy.__version__,
                            pandas=pd.__version__, matplotlib=matplotlib.__version__),
        "thread_environment": {k: os.environ.get(k) for k in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
    }
    _save_json(output / "metadata.json", metadata)
    start = perf_counter()
    try:
        observations, references, errors, diagnostics = [], [], [], []
        for experiment in experiments:
            raw, diag = simulate_sgd_experiment(experiment)
            h = experiment.conditions[0].config.learning_rate
            sgd = raw[raw.algorithm == "SGD"].copy()
            sgd["step"] = sgd.step.astype("int64")
            sgd["samples_processed"] = sgd.step * spec["batch_size"]
            observations.append(sgd)
            references.append(raw[raw.algorithm == "GF"].assign(reference_for_h=h))
            errors.append(paired_errors(raw))
            diagnostics.append(diag.assign(reference_for_h=h))
        raw = pd.concat(observations, ignore_index=True)
        summary, _ = summarize_results(raw)
        mapping = raw[["condition_id", "time", "step", "samples_processed", "learning_rate"]].drop_duplicates()
        summary = summary.merge(mapping, on=["condition_id", "time"], validate="one_to_one", sort=False)
        summary["ci95_gap_low"] = summary.ci95_low - summary.rank_floor
        summary["ci95_gap_high"] = summary.ci95_high - summary.rank_floor
        endpoints = summary[summary.samples_processed == spec["sample_budget"]].copy()
        if len(endpoints) != len(experiments) or not summary.n.eq(experiments[0].model.replicates).all():
            raise RuntimeError("Incomplete planned comparison; no available-only endpoint summary is published")
        raw.to_csv(output / "trajectories.csv", index=False)
        summary.to_csv(output / "summary.csv", index=False)
        endpoints.to_csv(output / "endpoints.csv", index=False)
        pd.concat(references, ignore_index=True).to_csv(output / "gf_reference.csv", index=False)
        pd.concat(errors, ignore_index=True).to_csv(output / "paired_errors.csv", index=False)
        pd.concat(diagnostics, ignore_index=True).to_csv(output / "solver_diagnostics.csv", index=False)
        metadata["simulation_and_summary_seconds"] = perf_counter() - start
        figures = output / "figures"
        figures.mkdir()
        plot_results(summary, endpoints, figures)
        metadata["status"] = "complete"
        metadata["saved_sgd_observations"] = len(raw)
        metadata["total_sgd_samples_across_candidates_and_replicates"] = (
            metadata["sgd_trajectories"] * spec["sample_budget"])
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata["elapsed_seconds"] = perf_counter() - start
        _save_json(output / "metadata.json", metadata)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sgd_course_demo.json")
    parser.add_argument("--output", help="Fresh directory; by default uses a timestamped directory")
    parser.add_argument("--replicates", type=int, help="Override only model.replicates, e.g. 4 for a smoke run")
    parser.add_argument("--preview", action="store_true", help="Validate and print resolved settings without running")
    args = parser.parse_args()
    try:
        spec = json.loads(Path(args.config).read_text())
        if args.replicates is not None:
            spec = copy.deepcopy(spec)
            spec.setdefault("model", {})["replicates"] = args.replicates
        if args.preview:
            print(json.dumps([e.to_dict() for e in resolve(spec)], indent=2, allow_nan=False))
        else:
            output = run(spec, args.output)
            print(f"Saved fixed-budget SGD comparison to {output}")
            table = pd.read_csv(output / "endpoints.csv")
            print(table[["learning_rate", "samples_processed", "n", "mean_gap_to_floor",
                         "ci95_gap_low", "ci95_gap_high"]].to_string(index=False))
    except (ValueError, FileExistsError, SGDStabilityError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
