"""Run configurable commuting-model GF experiments: python -m src.experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import time

import matplotlib
import numpy as np
import pandas as pd
import scipy

from .comparison import plot_comparison, summarize_results
from .dgps import initialize_bias, initialize_student, make_diagonal_spectrum
from .experiment_config import Condition, ExperimentConfig, SimulationConfig, positive_integer
from .methods_optimized import solve_paper_population_gf_optimized
from .metrics import rank_risk_floor


def _run_replicate(job):
    study_id, condition, replicate = job
    cfg = condition.config
    seed_sequence = [cfg.seed, cfg.d, cfg.rs, replicate]
    rng = np.random.default_rng(np.random.SeedSequence(seed_sequence))
    W0 = initialize_student(rng, cfg.d, cfg.rs, cfg.initialization_std)
    b0 = initialize_bias(rng, cfg.bias_initialization)
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    times, risks, mismatch, diagnostics = solve_paper_population_gf_optimized(
        W0, b0, lam, B, cfg.build_times(), delta=cfg.delta, rtol=cfg.rtol, atol=cfg.atol,
        max_step=np.inf if cfg.max_step is None else cfg.max_step, first_step=cfg.first_step,
        method=cfg.method, risk_evaluator=cfg.risk_evaluator, return_diagnostics=True,
        state_storage=cfg.state_storage,
    )
    if not (np.isfinite(risks).all() and np.isfinite(mismatch).all()):
        raise RuntimeError(f"Nonfinite output for {condition.label}, replicate {replicate}")
    floor = rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r)
    identity = {
        "study_id": study_id, "condition_id": cfg.condition_id, "label": condition.label,
        "alpha": cfg.alpha, "beta": cfg.beta, "d": cfg.d, "r": cfg.r, "rs": cfg.rs,
        "seed": cfg.seed, "replicate": replicate,
        "seed_sequence": json.dumps(seed_sequence), "rank_floor": floor,
    }
    rows = [{**identity, "time": float(t), "population_risk": float(risk),
             "bias_mismatch": float(e), "gap_to_floor": float(risk - floor)}
            for t, risk, e in zip(times, risks, mismatch)]
    return rows, {**identity, **diagnostics}


def simulate_experiment(spec, *, workers=None, return_diagnostics=False):
    """Return all raw trajectories in deterministic condition/replicate/time order.

    Uses Project 3's SeedSequence(seed, d, rs, replicate) convention and spawn
    process pool. Fixed d/rs/seed/init settings pair W0 and b0 across conditions.
    Neither condition ordering nor worker scheduling changes the random draws.
    """
    experiment = spec if isinstance(spec, ExperimentConfig) else ExperimentConfig.from_dict(spec)
    workers = experiment.workers if workers is None else workers
    positive_integer("workers", workers)
    jobs = [(experiment.study_id, condition, rep) for condition in experiment.conditions
            for rep in range(condition.config.replicates)]
    if workers == 1:
        batches = [_run_replicate(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            batches = list(pool.map(_run_replicate, jobs))
    raw = pd.DataFrame.from_records([row for batch, _ in batches for row in batch])
    if return_diagnostics:
        return raw, pd.DataFrame.from_records([diagnostics for _, diagnostics in batches])
    return raw


def simulate(config: SimulationConfig):
    """Python interface for one model condition and its random initializations."""
    return simulate_experiment(ExperimentConfig("simulation", (Condition("simulation", config),)))


def _code_version():
    root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                            cwd=root, text=True, stderr=subprocess.DEVNULL).strip())
        return {"commit": sha, "tracked_files_modified": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "tracked_files_modified": None}


def _save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_experiment(spec, output=None, *, workers=None):
    """Save a reproducible run in a new directory; never overwrite previous runs."""
    experiment = spec if isinstance(spec, ExperimentConfig) else ExperimentConfig.from_dict(spec)
    if workers is not None:
        positive_integer("workers", workers)
        experiment = replace(experiment, workers=workers)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(output) if output is not None else Path("results/experiments") / f"{experiment.study_id}-{stamp}"
    # Capture code state before creating any output. Inputs are validated first.
    code_version = _code_version()
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output / "config.json", spec.input_dict() if isinstance(spec, ExperimentConfig) else spec)
    _save_json(output / "resolved_config.json", experiment.to_dict())
    conditions = [{"condition_id": c.config.condition_id, "label": c.label, **c.config.to_dict(),
                   "rank_floor": rank_risk_floor(c.config.d, c.config.beta, c.config.alpha,
                                                  c.config.rs, c.config.r)}
                  for c in experiment.conditions]
    _save_json(output / "conditions.json", conditions)
    metadata = {
        "status": "running", "created_utc": stamp, "workers": experiment.workers,
        "solver": "Project 3 low-rank population GF / scipy",
        "methods": sorted({c.config.method for c in experiment.conditions}),
        "diagnostics": "solver_diagnostics.csv; accepted steps differ from saved output points",
        "rng": "PCG64 / SeedSequence(seed, d, rs, replicate)",
        "pairing": "same W0/b0 for equal seed, d, rs, replicate and initialization settings",
        "gf_convention": "Main-text risk ||Sigma^(1/2)(WW.T/rs-B)Sigma^(1/2)||_F^2 + e^2/2",
        "code": code_version,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "scipy": scipy.__version__,
                        "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "thread_environment": {name: os.environ.get(name) for name in (
            "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "uncertainty": "pointwise Student-t 95% CI; SD/MCSE/CI undefined for one replicate",
        "log_plot": "omits t=0, nonpositive means/floors, and intervals with nonpositive lower bounds",
    }
    _save_json(output / "metadata.json", metadata)
    start = time.perf_counter()
    try:
        raw, diagnostics = simulate_experiment(experiment, return_diagnostics=True)
        metadata["simulation_seconds"] = time.perf_counter() - start
        diagnostics.to_csv(output / "solver_diagnostics.csv", index=False)
        raw.to_csv(output / "trajectories.csv", index=False)
        summary, endpoints = summarize_results(raw)
        summary.to_csv(output / "summary.csv", index=False)
        endpoints.to_csv(output / "endpoints.csv", index=False)
        plot_comparison(summary, output / "figures", experiment.plot_scales)
        metadata.update(status="complete", trajectory_count=sum(c.config.replicates for c in experiment.conditions),
                        timepoint_rows=len(raw), elapsed_seconds=time.perf_counter() - start)
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                        elapsed_seconds=time.perf_counter() - start)
        _save_json(output / "metadata.json", metadata)
        raise
    _save_json(output / "metadata.json", metadata)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Phase 1 experiment JSON")
    parser.add_argument("--output", help="New output directory; defaults to a timestamped run")
    parser.add_argument("--workers", type=int, help="Override the configured process count")
    parser.add_argument("--preview", action="store_true", help="Validate and print resolved conditions without simulating or saving")
    args = parser.parse_args()
    try:
        with open(args.config, encoding="utf-8") as source:
            spec = json.load(source)
        if args.preview:
            experiment = ExperimentConfig.from_dict(spec)
            if args.workers is not None:
                positive_integer("workers", args.workers)
                experiment = replace(experiment, workers=args.workers)
            print(json.dumps(experiment.to_dict(), indent=2, allow_nan=False))
            return
        output = run_experiment(spec, args.output, workers=args.workers)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Saved experiment, raw results, summaries, metadata and figures to {output}")


if __name__ == "__main__":
    main()
