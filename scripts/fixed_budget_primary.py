"""Fixed-model, fixed-sample-budget SGD risk versus learning rate.

Main-grid selection and held-out validation use separate seed roots. The
underlying SGD update and failure handling are shared with the budget study.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from src.comparison import read_result_csv
from src.experiment_config import SimulationConfig
from scripts.fixed_budget_sweep import (THREAD_VARS, mean_interval, rate_label, run_rate,
                                         select_rates, summarize, write_json)


def validate_spec(spec):
    SimulationConfig(**spec["model"])
    for key in ("batch_size", "sample_budget", "save_every"):
        if type(spec[key]) is not int or spec[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if spec["sample_budget"] % spec["batch_size"]:
        raise ValueError("sample_budget must be an exact multiple of batch_size")
    for key in ("main_rates", "validation_rates"):
        rates = spec[key]
        if not rates or rates != sorted(set(rates)) or any(not np.isfinite(h) or h <= 0 for h in rates):
            raise ValueError(f"{key} must contain sorted, unique positive finite rates")
    if not set(spec["validation_rates"]).issubset(spec["main_rates"]):
        raise ValueError("validation_rates must be drawn from main_rates")
    roots = []
    for stage in ("main", "validation", "runtime_probe"):
        split = spec[stage]
        if type(split["replicates"]) is not int or split["replicates"] < 2:
            raise ValueError("At least two replicates per split are required")
        for name in ("init_seed", "data_seed"):
            if type(split[name]) is not int or split[name] < 0:
                raise ValueError("Seed roots must be nonnegative integers")
            roots.append(split[name])
    if len(set(roots)) != len(roots):
        raise ValueError("Main, validation and probe seed roots must be disjoint")
    for key in ("explosion_factor", "max_projected_seconds"):
        if not np.isfinite(spec[key]) or spec[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")


def freeze_validation(spec, main_summary):
    winner = select_rates(main_summary)[spec["sample_budget"]]
    rates = spec["main_rates"]
    index = rates.index(winner)
    neighbors = rates[max(0, index-1):min(len(rates), index+2)]
    return dict(sample_budget=spec["sample_budget"], selected_rate=winner,
                validation_rates=sorted(set(spec["validation_rates"]) | set(neighbors)),
                boundary_winner=index in (0, len(rates)-1),
                selection="Smallest main-grid complete-cohort mean risk; no survivor-only means; finite excursions stay in the score",
                validation_rule=spec["validation_rule"],
                created_utc=datetime.now(timezone.utc).isoformat())


def paired_table(endpoints, frozen):
    validation = endpoints[endpoints.stage == "validation"]
    selected = validation[validation.learning_rate == frozen["selected_rate"]].set_index("replicate")
    rows = []
    for rate, group in validation.groupby("learning_rate"):
        aligned = group.set_index("replicate").population_risk - selected.population_risk
        mean, low, high = mean_interval(aligned)
        rows.append(dict(selected_rate=frozen["selected_rate"], comparison_rate=rate,
                         n=len(aligned), n_paired=int(np.isfinite(aligned).sum()),
                         mean_difference=mean, ci_low=low, ci_high=high))
    return pd.DataFrame(rows)


def plot_results(out, summary, frozen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.25), layout="constrained")
    main = summary[summary.stage == "main"].sort_values("learning_rate")
    validation = summary[summary.stage == "validation"].sort_values("learning_rate")
    for ax in axes[:2]:
        for frame, label, color, marker in ((main, "Main grid", "#1b6194", "o"),
                                            (validation, "Independent validation", "#b66d2a", "s")):
            finite = frame[frame.mean_risk.notna()]
            if ax is axes[1]:
                finite = finite[finite.learning_rate.between(.03, .07)]
            ax.errorbar(finite.learning_rate, finite.mean_risk,
                        yerr=np.array([finite.mean_risk-finite.ci_low, finite.ci_high-finite.mean_risk]),
                        fmt=marker+"-", ms=3, lw=1, capsize=2, color=color, label=label)
        ax.axvline(frozen["selected_rate"], color="0.4", ls=":", lw=1)
        ax.grid(alpha=.15)
        ax.set(xlabel="Learning rate h", ylabel="Final population risk")
    axes[0].set(xscale="log", yscale="log", title="Full main-grid curve", xlim=(.0008, .115))
    axes[0].axhline(main.rank_floor.iloc[0], ls="--", lw=1, color="#66824e", label="Rank floor")
    bad = main[main.n_completed < main.n]
    if not bad.empty:
        axes[0].scatter(bad.learning_rate, [.92]*len(bad), transform=axes[0].get_xaxis_transform(),
                        marker="x", color="#a1262e", zorder=5)
        axes[0].text(.1, .82, "No finite\nendpoint", transform=axes[0].get_xaxis_transform(),
                     ha="right", va="top", fontsize=7, color="#a1262e")
    axes[1].set(title="Low-risk region", xlim=(.028, .072))
    axes[2].plot(main.learning_rate, main.n_nonfinite/main.n, "o-", color="#a1262e", ms=3, label="Nonfinite")
    axes[2].plot(main.learning_rate, main.n_exploding_finite/main.n, "s-", color="#bd8d32", ms=3, label="Finite excursion")
    axes[2].set(xscale="log", xlabel="Learning rate h", ylabel="Fraction of main runs",
                title="Numerical outcomes", ylim=(-.03, 1.05), xlim=(.0008, .115))
    axes[2].grid(alpha=.15); axes[2].legend(fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(out/f"learning_rate_curve.{extension}", dpi=220)
    plt.close(fig)


def _verify_rate_file(path, stage, rate, cohort, spec):
    """Check every saved step, including the finite prefix of a failed run."""
    raw = read_result_csv(path)
    if not (raw.stage.eq(stage).all() and raw.learning_rate.eq(rate).all()):
        raise ValueError(f"Stage or learning rate mismatch in {path}")
    if set(raw.replicate) != set(cohort.index):
        raise ValueError(f"Missing or unexpected replicate in {path}")
    if not raw.samples.eq(raw.step * spec["batch_size"]).all():
        raise ValueError(f"Incorrect sample counts in {path}")
    if not np.isfinite(raw[["population_risk", "peak_risk", "bias_mismatch"]]).all().all():
        raise ValueError(f"Nonfinite observation in {path}")

    matched = 0
    for rep, trajectory in raw.groupby("replicate"):
        endpoint = cohort.loc[rep]
        for field in ("initial_state_sha256", "data_seed_sequence"):
            if not trajectory[field].eq(endpoint[field]).all():
                raise ValueError(f"{field} mismatch in {path}, replicate {rep}")
        if endpoint.status == "nonfinite":
            if not (0 < endpoint.failure_step <= endpoint.steps_planned
                    and pd.notna(endpoint.error) and str(endpoint.error).strip()
                    and pd.isna(endpoint.population_risk)):
                raise ValueError(f"Invalid failure record in {path}, replicate {rep}")
            last = endpoint.failure_step - 1
        else:
            last = endpoint.steps_planned
            if not np.isfinite(endpoint.population_risk):
                raise ValueError(f"Missing finite endpoint in {path}, replicate {rep}")
            np.testing.assert_allclose(trajectory.population_risk.iloc[-1], endpoint.population_risk,
                                       rtol=1e-14, atol=1e-15)
            matched += 1
        expected_steps = [*range(0, int(last), spec["save_every"]), last]
        if endpoint.last_finite_step != last or trajectory.step.tolist() != expected_steps:
            raise ValueError(f"Incorrect saved steps in {path}, replicate {rep}")
        np.testing.assert_allclose(trajectory.peak_risk.iloc[-1], endpoint.peak_risk,
                                   rtol=1e-14, atol=1e-15)
    return matched


def _check_results(spec, out, endpoints, summary, frozen):
    validate_spec(spec)
    checks = {}
    finite_count = 0
    if set(endpoints.stage) != {"main", "validation"}:
        raise ValueError("Expected both main and validation endpoints")
    if not endpoints.status.isin(["stable_observed", "exploding_finite", "nonfinite"]).all():
        raise ValueError("Unknown trajectory status")
    for stage, rates in (("main", spec["main_rates"]), ("validation", frozen["validation_rates"])):
        g = endpoints[endpoints.stage == stage]
        n = spec[stage]["replicates"]
        expected = pd.MultiIndex.from_product([rates, range(n)])
        actual = pd.MultiIndex.from_frame(g[["learning_rate", "replicate"]])
        if not actual.sort_values().equals(expected):
            raise ValueError(f"Missing, duplicate or unexpected {stage} endpoints")
        if not (g.sample_budget.eq(spec["sample_budget"]).all()
                and g.steps_planned.eq(spec["sample_budget"] // spec["batch_size"]).all()):
            raise ValueError(f"Incorrect {stage} sample budget")
        for field in ("initial_state_sha256", "data_seed_sequence"):
            if g[field].isna().any() or not g.groupby("replicate")[field].nunique().eq(1).all():
                raise ValueError(f"Unpaired {field} in {stage}")

        files = {out / stage / f"trajectories_{rate_label(h)}.csv.gz": h for h in rates}
        present = set((out / stage).glob("trajectories_*.csv.gz"))
        if present != set(files):
            differences = sorted(p.name for p in present.symmetric_difference(files))
            raise ValueError(f"Missing or unexpected {stage} trajectory files: {differences}")
        for path, rate in files.items():
            cohort = g[g.learning_rate == rate].set_index("replicate")
            finite_count += _verify_rate_file(path, stage, rate, cohort, spec)
        checks[stage] = dict(rates=len(rates), runs=len(g), replicates_per_rate=n,
                             nonfinite=int(g.status.eq("nonfinite").sum()),
                             finite_excursions=int(g.status.eq("exploding_finite").sum()))

    if finite_count != endpoints.population_risk.notna().sum():
        raise ValueError("Incomplete verification of finite endpoints")
    pd.testing.assert_frame_equal(summary.reset_index(drop=True), summarize(endpoints),
                                  check_dtype=False, rtol=1e-12, atol=1e-14)
    checks.update(status="passed", finite_endpoints_matched_to_raw=finite_count,
                  complete_cohort_scoring=True, independent_seed_roots=True,
                  paired_initialization_and_data_across_rates=True)
    return checks


def verify_results(spec, out, endpoints, summary, frozen):
    """Record failures too, so a failed recheck cannot leave a stale pass."""
    path = Path(out) / "verification.json"
    try:
        checks = _check_results(spec, Path(out), endpoints, summary, frozen)
    except Exception as exc:
        write_json(path, {"status": "failed", "error": str(exc)})
        raise
    write_json(path, checks)
    return checks


def run(spec, out):
    validate_spec(spec)
    if any(os.environ.get(k) != "1" for k in THREAD_VARS):
        raise ValueError("Set OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1")
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    write_json(out/"config.json", spec)
    metadata = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                    model=spec["model"], sample_budget=spec["sample_budget"],
                    python=sys.version, platform=platform.platform(), numpy=np.__version__,
                    scipy=scipy.__version__, pandas=pd.__version__,
                    thread_environment={key:os.environ.get(key) for key in THREAD_VARS})
    write_json(out/"metadata.json", metadata)
    start = perf_counter()
    try:
        probe = out/"runtime_probe"; probe.mkdir()
        probe_spec = json.loads(json.dumps(spec));probe_spec["pilot"] = spec["runtime_probe"]
        run_rate(probe_spec, "pilot", .002, [spec["batch_size"]*64], probe)
        times = pd.concat([pd.read_csv(p) for p in (probe/"pilot").glob("executions_*.csv")])
        per_update = float(np.median(times.seconds/64))
        upper_runs = len(spec["main_rates"])*spec["main"]["replicates"] + (len(spec["validation_rates"])+3)*spec["validation"]["replicates"]
        projection = per_update*upper_runs*spec["sample_budget"]/spec["batch_size"]
        write_json(out/"runtime_projection.json", dict(seconds_per_update=per_update, upper_runs=upper_runs,
                   projected_trajectory_seconds=projection, excludes="Imports, plotting and disk output"))
        if projection > spec["max_projected_seconds"]:
            raise RuntimeError("Projected cost exceeds configured limit")
        records = []
        for rate in spec["main_rates"]:
            records.extend(run_rate(spec, "main", rate, [spec["sample_budget"]], out))
        main_summary = summarize(pd.DataFrame(records))
        main_summary.to_csv(out/"main_summary.csv", index=False)
        frozen = freeze_validation(spec, main_summary)
        write_json(out/"frozen_selection.json", frozen)
        for rate in frozen["validation_rates"]:
            records.extend(run_rate(spec, "validation", rate, [spec["sample_budget"]], out))
        endpoints = pd.DataFrame(records);endpoints.to_csv(out/"endpoints.csv", index=False)
        summary = summarize(endpoints);summary.to_csv(out/"summary.csv", index=False)
        paired_table(endpoints, frozen).to_csv(out/"paired_validation.csv", index=False)
        executions = pd.concat([pd.read_csv(p) for stage in ("main", "validation")
                                for p in (out/stage).glob("executions_*.csv")])
        executions.to_csv(out/"executions.csv", index=False)
        verify_results(spec, out, endpoints, summary, frozen)
        plot_results(out, summary, frozen)
        paths = [Path(__file__), Path("scripts/fixed_budget_sweep.py"), *Path("src").glob("*.py")]
        metadata.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=perf_counter()-start, scientific_trajectories=len(executions),
                        timing_trajectories=spec["runtime_probe"]["replicates"],
                        nonfinite_trajectories=int(executions.failure_step.notna().sum()),
                        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                        uncertainty="Pointwise Student-t mean intervals over independent runs; paired differences across rates within validation; no multiple-comparison correction",
                        failure_policy="Nonfinite paths retain finite prefixes and failure steps; incomplete cohorts are unscored; finite excursions stay in cohort means",
                        observations="Exact population risk checked each update; scalar trajectories saved every save_every updates plus endpoints and the last finite observation before failure")
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=perf_counter()-start)
        write_json(out/"metadata.json", metadata)
        raise
    write_json(out/"metadata.json", metadata)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fixed_budget_primary.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(json.loads(args.config.read_text()), args.output))
