"""Research validation under a fixed spectral sum, with separate resource axes.

No GF/SGD update is implemented here: both paths call the existing solvers.
The pilot always runs before comparisons; --phase supports inspecting each stage.
"""
import argparse
import copy
import csv
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm, t as student_t

from src.dgps import make_diagonal_spectrum
from src.experiment_config import ConstrainedSweep, SimulationConfig, finite_number, positive_integer
from src.experiments import _code_version, _save_json
from src.methods import population_risk_and_gradients
from src.methods_optimized import solve_paper_population_gf_optimized
from src.metrics import rank_risk_floor
from src.sgd import SGDConfig, SGDStabilityError, batch_seed_sequences, solve_minibatch_sgd
from src.sgd_experiments import MODEL_FIELDS, identifier, initial_state


THREADS = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
STATUSES = ("stable_observed", "exploding_finite", "nonfinite")


def integer_ratio(numerator, denominator, name):
    ratio = numerator / denominator
    if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio), rtol=1e-12, atol=0):
        raise ValueError(f"{name} must be an exact positive integer; no rounding of horizons/budgets")
    return int(round(ratio))


def unique_values(values, name, integer=False):
    if not isinstance(values, list) or not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must be a nonempty unique array")
    for v in values:
        if integer:
            positive_integer(name, v)
        else:
            finite_number(name, v, strict=True)


class Study:
    def __init__(self, spec):
        names = {"study_id", "constraint", "models", "base", "replicates", "sgd_seed", "noise_std",
                 "learning_rates", "batch_sizes", "fixed_time", "sample_budget", "time_intervals",
                 "budget_intervals", "pilot_steps", "pilot_repeats", "max_projected_comparison_seconds", "stability"}
        if not isinstance(spec, dict) or set(spec) != names:
            raise ValueError(f"Study needs exactly {sorted(names)}")
        self.spec = copy.deepcopy(spec)
        self.constraint = ConstrainedSweep.from_dict(spec["constraint"])
        if self.constraint.relation != "alpha+beta":
            raise ValueError("This study requires a fixed alpha+beta")
        if not isinstance(spec["study_id"], str) or not spec["study_id"].strip():
            raise ValueError("study_id must be a nonempty string")
        for key in ("replicates", "sample_budget", "time_intervals", "budget_intervals", "pilot_steps", "pilot_repeats"):
            positive_integer(key, spec[key], minimum=2 if key in ("replicates", "pilot_repeats") else 1)
        positive_integer("sgd_seed", spec["sgd_seed"], minimum=0)
        finite_number("noise_std", spec["noise_std"])
        for key in ("fixed_time", "max_projected_comparison_seconds"):
            finite_number(key, spec[key], strict=True)
        unique_values(spec["learning_rates"], "learning_rates")
        unique_values(spec["batch_sizes"], "batch_sizes", integer=True)
        if not isinstance(spec["base"], dict) or set(spec["base"]) - (MODEL_FIELDS - {"d", "r", "rs", "alpha", "beta", "replicates"}):
            raise ValueError("base may contain existing initialization/GF settings only")
        models = spec["models"]
        if not isinstance(models, list) or not models or any(not isinstance(m, dict) or set(m) != {"d", "r", "rs"} for m in models):
            raise ValueError("models must list explicit d, r and rs")
        if len({m["d"] for m in models}) != len(models):
            raise ValueError("Use one rank/width pair per dimension in this study")
        stress = spec["stability"]
        if not isinstance(stress, dict) or set(stress) != {"learning_rates", "batch_sizes", "steps", "checkpoints", "replicates", "explosion_factor", "sensitivity_factors"}:
            raise ValueError("Invalid stability settings")
        for key in ("learning_rates", "sensitivity_factors"):
            unique_values(stress[key], key)
        unique_values(stress["batch_sizes"], "stability batch_sizes", integer=True)
        positive_integer("stability steps", stress["steps"])
        positive_integer("stability replicates", stress["replicates"], minimum=2)
        unique_values(stress["checkpoints"], "checkpoints", integer=True)
        if sorted(stress["checkpoints"]) != stress["checkpoints"] or stress["checkpoints"][-1] != stress["steps"]:
            raise ValueError("stability checkpoints must increase and include the final step")
        finite_number("explosion_factor", stress["explosion_factor"], minimum=1, strict=True)
        if stress["explosion_factor"] not in stress["sensitivity_factors"] or min(stress["sensitivity_factors"]) <= 1:
            raise ValueError("sensitivity factors must exceed one and include the primary factor")
        # Construct all model and SGD settings now, before allocating an output directory.
        self.models = self.build_models()
        self.conditions = self.build_conditions()
        for h in stress["learning_rates"]:
            for batch in stress["batch_sizes"]:
                SGDConfig(learning_rate=h, batch_size=batch, steps=stress["steps"], save_every=1,
                          seed=spec["sgd_seed"], noise_std=spec["noise_std"])

    @property
    def fingerprint(self):
        return identifier(self.spec, "study_")

    def build_models(self):
        maximum_time = max(self.spec["fixed_time"], self.spec["sample_budget"] * max(self.spec["learning_rates"]) / min(self.spec["batch_sizes"]))
        models = []
        for dimensions in sorted(self.spec["models"], key=lambda m: m["d"]):
            for condition in self.constraint.conditions():
                cfg = SimulationConfig(**self.spec["base"], **dimensions, alpha=condition["alpha"], beta=condition["beta"],
                                       replicates=self.spec["replicates"], time_max=maximum_time,
                                       time_grid="linear", n_time_points=2)
                models.append(cfg)
        return models

    def build_conditions(self):
        conditions = []
        for cfg in self.models:
            for protocol in ("fixed_time", "fixed_budget"):
                for h in self.spec["learning_rates"]:
                    for batch in self.spec["batch_sizes"]:
                        steps = integer_ratio(self.spec["fixed_time"], h, "fixed_time / h") if protocol == "fixed_time" else integer_ratio(self.spec["sample_budget"], batch, "sample_budget / batch")
                        intervals = self.spec["time_intervals"] if protocol == "fixed_time" else self.spec["budget_intervals"]
                        stride = integer_ratio(steps, intervals, "steps / observation_intervals")
                        scfg = SGDConfig(learning_rate=h, batch_size=batch, steps=steps, save_every=stride,
                                         seed=self.spec["sgd_seed"], noise_std=self.spec["noise_std"])
                        payload = dict(protocol=protocol, model=cfg.to_dict(), sgd=scfg.to_dict())
                        conditions.append({"condition_id": identifier(payload, "spectral_"), "model_id": cfg.condition_id,
                                           **payload, "final_time": steps*h, "samples": steps*batch})
        return conditions


def rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def pilot_worker(payload):
    cfg = SimulationConfig(**payload["model"])
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    W, b, _ = initial_state(cfg, 1000)
    scfg = SGDConfig(**payload["sgd"])
    measurements = []
    for repeat in range(payload["repeats"]):
        tick = perf_counter()
        trajectory = solve_minibatch_sgd(W, b, lam, B, scfg, delta=cfg.delta, replicate=1000,
                                         risk_evaluator=cfg.risk_evaluator)
        seconds = perf_counter() - tick
        times = trajectory.times
        tick = perf_counter()
        _, _, _, diag = solve_paper_population_gf_optimized(
            W, b, lam, B, times, delta=cfg.delta, rtol=cfg.rtol, atol=cfg.atol,
            method=cfg.method, risk_evaluator=cfg.risk_evaluator, state_storage=cfg.state_storage,
            max_step=np.inf if cfg.max_step is None else cfg.max_step, first_step=cfg.first_step,
            return_diagnostics=True)
        measurements.append(dict(d=cfg.d, r=cfg.r, rs=cfg.rs, beta=cfg.beta, batch_size=scfg.batch_size,
                                 repeat=repeat, steps=scfg.steps, seconds=seconds, seconds_per_update=seconds/scfg.steps,
                                 risk_seconds=trajectory.diagnostics["risk_seconds"], gf_seconds=perf_counter()-tick,
                                 gf_nfev=diag["nfev"], gf_accepted_steps=diag["accepted_steps"], peak_rss_mib=rss_mib()))
    return measurements


def run_pilot(study, output):
    measurements = []
    for dimensions in sorted(study.spec["models"], key=lambda m: m["d"]):
        cfg = next(c for c in study.models if c.d == dimensions["d"])
        for batch in study.spec["batch_sizes"]:
            steps = study.spec["pilot_steps"]
            scfg = SGDConfig(steps=steps, batch_size=batch, save_every=max(1, steps//32),
                             seed=study.spec["sgd_seed"], noise_std=study.spec["noise_std"])
            payload = dict(model=cfg.to_dict(), sgd=scfg.to_dict(), repeats=study.spec["pilot_repeats"])
            proc = subprocess.run([sys.executable, "-m", "scripts.sgd_spectral_study", "--pilot-worker", json.dumps(payload)],
                                  env={**os.environ, **THREADS}, text=True, capture_output=True, timeout=120)
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            measurements.extend(json.loads(proc.stdout))
        print(f"Pilot d={cfg.d} completed before larger dimensions", flush=True)
    table = pd.DataFrame(measurements)
    table.to_csv(output / "pilot_measurements.csv", index=False)
    summary = table.groupby(["d", "r", "rs", "batch_size"], as_index=False).agg(
        median_seconds_per_update=("seconds_per_update", "median"), min_seconds=("seconds", "min"),
        median_seconds=("seconds", "median"), max_seconds=("seconds", "max"), peak_rss_mib=("peak_rss_mib", "max"))
    summary.to_csv(output / "pilot_summary.csv", index=False)
    cost = {(int(row.d), int(row.batch_size)): row.median_seconds_per_update for row in summary.itertuples()}
    estimates = []
    for protocol in ("fixed_time", "fixed_budget"):
        for d in sorted({m.d for m in study.models}):
            conditions = [c for c in study.conditions if c["protocol"] == protocol and c["model"]["d"] == d]
            seconds = sum(c["sgd"]["steps"] * cost[d, c["sgd"]["batch_size"]] * study.spec["replicates"] for c in conditions)
            estimates.append(dict(protocol=protocol, d=d, projected_sgd_seconds=seconds))
    pd.DataFrame(estimates).to_csv(output / "runtime_projection.csv", index=False)
    total = sum(row["projected_sgd_seconds"] for row in estimates)
    _save_json(output / "pilot_complete.json", dict(study_fingerprint=study.fingerprint,
               projected_sgd_seconds=total, excludes="GF full-horizon solves, CSV, statistics, stress study and plotting",
               code=_code_version(), environment=dict(python=platform.python_version(), numpy=np.__version__,
               scipy=scipy.__version__, platform=platform.platform()), threads=THREADS,
               memory_scope="fresh process per d/batch; high-water RSS includes imports and all three repeats"))
    print(f"Projected comparison SGD time: {total:.1f}s (before GF, output and stress checks)", flush=True)
    return total


def require_pilot(study, output):
    pilot = json.loads((output / "pilot_complete.json").read_text())
    if pilot["study_fingerprint"] != study.fingerprint:
        raise ValueError("Pilot belongs to different settings; use a fresh output folder")
    if pilot["projected_sgd_seconds"] > study.spec["max_projected_comparison_seconds"]:
        raise ValueError("Pilot exceeds the configured runtime budget; revise the design and benchmark it first")


def classify_trace(trace, failure_step, checkpoint, factor):
    """Operational finite-window classification; never a proof of stability."""
    if failure_step is not None and failure_step <= checkpoint:
        return "nonfinite"
    prefix = [point for point in trace if point[0] <= checkpoint]
    if not prefix or prefix[0][0] != 0 or prefix[-1][0] != checkpoint:
        raise ValueError("A finite checkpoint needs its complete observed prefix")
    cutoff = factor * max(1., prefix[0][1])
    return "exploding_finite" if max(point[1] for point in prefix) > cutoff else "stable_observed"


def mean_interval(values, planned):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite outcomes must be counted as failures, not averaged")
    n = len(values)
    mean = float(np.mean(values)) if n else np.nan
    sd = float(np.std(values, ddof=1)) if n > 1 else np.nan
    mcse = sd / np.sqrt(n) if n else np.nan
    half = float(student_t.ppf(.975, n-1)) * mcse if n > 1 else np.nan
    complete = n == planned
    return dict(n=n, n_planned=planned, mean_available=mean,
                mean=mean if complete else np.nan, sd=sd, mcse=mcse,
                ci95_low=mean-half if complete else np.nan, ci95_high=mean+half if complete else np.nan)


def wilson_interval(count, n):
    if not 0 <= count <= n or n < 1:
        raise ValueError("Invalid binomial counts")
    z = norm.ppf(.975)
    p = count/n
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return max(0., center-half), min(1., center+half)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sgd_spectral_study.json")
    parser.add_argument("--output", type=Path, default=Path("results/sgd_spectral_study"))
    parser.add_argument("--phase", choices=("pilot", "comparisons", "stability", "report", "all"), default="all")
    parser.add_argument("--pilot-worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pilot_worker:
        print(json.dumps(pilot_worker(json.loads(args.pilot_worker)), allow_nan=False))
        return
    study = Study(json.loads(Path(args.config).read_text()))
    output = args.output
    if args.phase in ("pilot", "all"):
        output.mkdir(parents=True, exist_ok=False)
        _save_json(output / "config.json", study.spec)
        _save_json(output / "conditions.json", study.conditions)
        run_pilot(study, output)
    if args.phase != "pilot":
        require_pilot(study, output)
        raise NotImplementedError("Comparison/stability stages are being added after pilot validation")


if __name__ == "__main__":
    main()
