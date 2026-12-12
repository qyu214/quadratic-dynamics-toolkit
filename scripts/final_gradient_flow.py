"""Formal anisotropy and width experiments, using the existing GF solver.

Run from the repository root with ``python -m scripts.final_gradient_flow``.
An optional --reuse directory must contain resolved_config.json and trajectories.csv.
Only identical model, numerical, seed and time-grid settings are reused.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import matplotlib
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student_t

from src.comparison import read_result_csv, summarize_results
from src.dgps import initialize_bias, initialize_student
from src.experiment_config import ExperimentConfig
from src.experiments import _run_replicate
from src.metrics import rank_risk_floor


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scientific_settings(config):
    values = config.to_dict()
    values.pop("replicates")
    return values


def import_source(source, experiment):
    """Validate reusable trajectories, preserving one observation per seed/time."""
    source = Path(source)
    old = ExperimentConfig.from_dict(json.loads((source / "resolved_config.json").read_text()))
    raw = read_result_csv(source / "trajectories.csv")
    diagnostic_path = source / "solver_diagnostics.csv"
    diagnostics = pd.read_csv(diagnostic_path) if diagnostic_path.exists() else pd.DataFrame()
    imported = {}
    for condition in experiment.conditions:
        for previous in old.conditions:
            if scientific_settings(condition.config) != scientific_settings(previous.config):
                continue
            cfg = condition.config
            expected_times = cfg.build_times()
            expected_floor = rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r)
            matching = raw[raw.condition_id == previous.config.condition_id]
            for rep, group in matching.groupby("replicate"):
                if rep != int(rep):
                    raise ValueError(f"Invalid replicate in {source}")
                rep = int(rep)
                if rep < 0 or rep >= cfg.replicates:
                    continue
                group = group.sort_values("time").copy()
                times = group.time.to_numpy()
                # geomspace can differ by a few ulps between math libraries.
                if (len(times) != len(expected_times) or np.any(np.diff(times) <= 0)
                        or not np.allclose(times, expected_times, rtol=8*np.finfo(float).eps, atol=0)):
                    raise ValueError(f"Time grid mismatch in {source}, replicate {rep}")
                if not np.isfinite(group[["population_risk", "bias_mismatch", "gap_to_floor"]]).all().all():
                    raise ValueError(f"Nonfinite source trajectory in {source}")
                for key in ("d", "r", "rs", "alpha", "beta", "seed"):
                    if not (group[key] == getattr(cfg, key)).all():
                        raise ValueError(f"Source {key} disagrees with configuration in {source}")
                seed = [cfg.seed, cfg.d, cfg.rs, rep]
                if any(json.loads(value) != seed for value in group.seed_sequence.unique()):
                    raise ValueError(f"Incorrect seed sequence in {source}, replicate {rep}")
                if not np.allclose(group.rank_floor, expected_floor, atol=1e-14, rtol=1e-13):
                    raise ValueError(f"Incorrect source rank floor in {source}")
                if not np.allclose(group.population_risk - group.rank_floor,
                                   group.gap_to_floor, atol=1e-13, rtol=1e-12):
                    raise ValueError(f"Inconsistent source risk floor in {source}")
                # Both are grouping keys. Imported and fresh replicates must
                # share the exact same values when computing means and CIs.
                group["time"] = expected_times
                group["rank_floor"] = expected_floor
                group["gap_to_floor"] = group.population_risk - expected_floor
                group["source_run"] = str(source)
                group["study_id"] = experiment.study_id
                group["condition_id"] = condition.config.condition_id
                group["label"] = condition.label
                diag = {}
                if not diagnostics.empty:
                    rows = diagnostics[(diagnostics.condition_id == previous.config.condition_id)
                                       & (diagnostics.replicate == rep)]
                    if len(rows) == 1:
                        diag = rows.iloc[0].to_dict()
                diag.update(study_id=experiment.study_id, condition_id=condition.config.condition_id,
                            label=condition.label, replicate=rep, source_run=str(source), status="complete")
                key = cfg.condition_id, rep
                if key in imported:
                    raise ValueError(f"Overlapping trajectories in {source} for {key}")
                imported[key] = (group, diag)
    return imported


def paired_contrasts(raw):
    """Paired A contrasts only; width seeds are independent by design."""
    final = raw[(raw.rs == 32) & (raw.time == raw.time.max())]
    paired = final.pivot(index="replicate", columns="beta", values="population_risk")
    rows = []
    for low, high in ((0.1, 0.35), (0.35, 0.6), (0.1, 0.6)):
        difference = paired[high] - paired[low]
        n = difference.count()
        se = difference.std(ddof=1) / np.sqrt(n)
        radius = student_t.ppf(.975, n - 1) * se
        rows.append(dict(beta_high=high, beta_low=low, n=n, time=raw.time.max(),
                         mean_difference=difference.mean(), sd_difference=difference.std(ddof=1),
                         mcse_difference=se, ci95_low=difference.mean()-radius,
                         ci95_high=difference.mean()+radius))
    return pd.DataFrame(rows)


def initialization_table(experiment):
    rows = []
    for condition in experiment.conditions:
        cfg = condition.config
        for rep in range(cfg.replicates):
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, cfg.d, cfg.rs, rep]))
            W = initialize_student(rng, cfg.d, cfg.rs, cfg.initialization_std)
            b = initialize_bias(rng, cfg.bias_initialization)
            std = cfg.d**(-.5) if cfg.initialization_std == "paper" else cfg.initialization_std
            rows.append(dict(condition_id=cfg.condition_id, rs=cfg.rs, beta=cfg.beta,
                             replicate=rep, W_entry_sd=std,
                             normalized_weight_trace=float(np.sum(W*W)/cfg.rs), b0=b,
                             W0_sha256=hashlib.sha256(W.tobytes()).hexdigest()))
    return pd.DataFrame(rows)


def plot_results(summary, endpoints, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    output.mkdir()
    fig = Figure(figsize=(10.0, 3.65), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    anisotropy = summary[(summary.rs == 32) & (summary.time > 0)]
    for beta, group in anisotropy.groupby("beta"):
        floor = group.rank_floor.to_numpy()
        line, = axes[0].plot(group.time, group.mean_gap_to_floor, label=rf"$\beta={beta:g}$")
        axes[0].fill_between(group.time, group.ci95_low-floor, group.ci95_high-floor,
                             color=line.get_color(), alpha=.2)
    axes[0].set(xscale="log", yscale="log", xlabel="Gradient-flow time", ylabel="Risk minus rank floor",
                title="A. Anisotropy; width 32")
    axes[0].legend(fontsize=9)
    width = endpoints[endpoints.beta == .35].sort_values("rs")
    x = np.arange(len(width))
    axes[1].bar(x, width.rank_floor, label="Rank floor", color="#647c91")
    axes[1].bar(x, width.mean_gap_to_floor, bottom=width.rank_floor,
                label="Finite-time excess", color="#c98b4b")
    axes[1].errorbar(x, width.mean_risk,
                    yerr=np.vstack([width.mean_risk-width.ci95_low, width.ci95_high-width.mean_risk]),
                    fmt="none", color="black", capsize=3)
    axes[1].set(xticks=x, xticklabels=width.rs.astype(str), xlabel="Student width", ylabel="Population risk",
                title="B. Width; risk at time 80")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.supxlabel("32 initializations per condition; pointwise 95% t intervals for the mean", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(output/f"report_gradient_flow.{ext}", dpi=200)
    for name, subset in (("anisotropy", summary[summary.rs == 32]),
                         ("width", summary[summary.beta == .35])):
        from src.comparison import comparison_figure
        for metric in ("risk", "gap"):
            detail = comparison_figure(subset, "loglog", metric=metric)
            for ext in ("png", "pdf"):
                detail.savefig(output/f"{name}_{metric}.{ext}", dpi=180)


def run(config, output, sources=()):
    spec = json.loads(Path(config).read_text())
    experiment = ExperimentConfig.from_dict(spec)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/"config.json").write_text(json.dumps(spec, indent=2)+"\n")
    (output/"resolved_config.json").write_text(json.dumps(experiment.to_dict(), indent=2)+"\n")
    cache = {}
    for source in sources:
        imported = import_source(source, experiment)
        for key, value in imported.items():
            if key in cache:
                raise ValueError(f"Overlapping reuse sources for {key}")
            cache[key] = value
    metadata = dict(status="running", created_utc=datetime.now(timezone.utc).isoformat(),
                    environment=dict(python=platform.python_version(), platform=platform.platform(),
                                     numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                                     matplotlib=matplotlib.__version__),
                    source_hashes={str(Path(p)/name):digest(Path(p)/name)
                                   for p in sources for name in ("resolved_config.json", "trajectories.csv")},
                    code_sha256={str(p):digest(p) for p in [Path(__file__), *Path("src").glob("*.py")]},
                    rng="PCG64 / SeedSequence(seed, d, rs, replicate)",
                    pairing="Same W0 and b0 across beta at fixed width; independent seeds across widths",
                    initialization="W_ij ~ N(0,1/d), b0 ~ N(0,1); E[WW^T/rs]=I/d for every width",
                    uncertainty="Pointwise 95% Student-t CI across initializations, not simultaneous bands",
                    thread_environment={key:os.environ.get(key) for key in (
                        "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    def save_metadata():
        (output/"metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")
    save_metadata()
    started = time.perf_counter()
    raw_chunks, diagnostics, failures = [], [], []
    for condition in experiment.conditions:
        for rep in range(condition.config.replicates):
            key = condition.config.condition_id, rep
            if key in cache:
                frame, diag = cache[key]
            else:
                try:
                    rows, diag = _run_replicate((experiment.study_id, condition, rep))
                    frame = pd.DataFrame(rows)
                    frame["source_run"] = "new"
                    diag.update(source_run="new", status="complete")
                except Exception as exc:
                    failure = dict(condition_id=key[0], replicate=rep, status="failed",
                                   error=f"{type(exc).__name__}: {exc}")
                    failures.append(failure)
                    diagnostics.append(failure)
                    continue
            raw_chunks.append(frame)
            diagnostics.append(diag)
        print(f"Finished {condition.label}", flush=True)
    raw = pd.concat(raw_chunks, ignore_index=True) if raw_chunks else pd.DataFrame()
    raw.to_csv(output/"trajectories.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output/"solver_diagnostics.csv", index=False)
    (output/"failures.json").write_text(json.dumps(failures, indent=2)+"\n")
    metadata.update(elapsed_seconds=time.perf_counter()-started, reused_trajectories=len(cache),
                    new_trajectories=len(raw_chunks)-len(cache), successful_trajectories=len(raw_chunks),
                    failed_trajectories=len(failures), timepoint_rows=len(raw))
    if failures:
        metadata["status"] = "failed"
        save_metadata()
        raise RuntimeError("Failures recorded; refusing a complete-case scientific summary")
    summary, endpoints = summarize_results(raw)
    summary["ci95_gap_low"] = summary.ci95_low-summary.rank_floor
    summary["ci95_gap_high"] = summary.ci95_high-summary.rank_floor
    endpoints["ci95_gap_low"] = endpoints.ci95_low-endpoints.rank_floor
    endpoints["ci95_gap_high"] = endpoints.ci95_high-endpoints.rank_floor
    summary.to_csv(output/"summary.csv", index=False)
    endpoints.to_csv(output/"endpoints.csv", index=False)
    paired_contrasts(raw).to_csv(output/"paired_anisotropy_contrasts.csv", index=False)
    initialization_table(experiment).to_csv(output/"initializations.csv", index=False)
    plot_results(summary, endpoints, output/"figures")
    metadata["status"] = "complete"
    save_metadata()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final_gradient_flow.json")
    parser.add_argument("--output", required=True, help="New output directory; never overwrites")
    parser.add_argument("--reuse", action="append", default=[], help="Existing validated run; repeat as needed")
    args = parser.parse_args()
    print(run(args.config, args.output, args.reuse))


if __name__ == "__main__":
    main()
