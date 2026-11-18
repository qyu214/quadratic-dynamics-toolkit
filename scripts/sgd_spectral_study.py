"""Research validation under a fixed spectral sum, with separate resource axes.

No GF/SGD update is implemented here: both paths call the existing solvers.
The pilot always runs before comparisons; --phase supports inspecting each stage.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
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
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name} must be a nonempty unique array")
    for v in values:
        if integer:
            positive_integer(name, v)
        else:
            finite_number(name, v, strict=True)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")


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
        for model in models:
            for key in ("d", "r", "rs"):
                positive_integer(key, model[key])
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


class CSVLog:
    """Stream scalar records, keeping orchestration memory independent of run count."""
    def __init__(self, path):
        self.path = Path(path)
        self.writer = None

    def __enter__(self):
        opener = gzip.open if self.path.suffix == ".gz" else open
        self.file = opener(self.path, "xt", newline="")
        return self

    def write(self, record):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(record), lineterminator="\n")
            self.writer.writeheader()
        self.writer.writerow(record)

    def __exit__(self, *exc):
        self.file.close()


def identity(cfg):
    return dict(model_id=cfg.condition_id, d=cfg.d, r=cfg.r, rs=cfg.rs, alpha=cfg.alpha, beta=cfg.beta,
                rank_floor=rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r))


def gf_solve(cfg, W, b, lam, B, times, **overrides):
    options = dict(delta=cfg.delta, rtol=cfg.rtol, atol=cfg.atol, method=cfg.method,
                   risk_evaluator=cfg.risk_evaluator, state_storage=cfg.state_storage,
                   first_step=cfg.first_step, max_step=np.inf if cfg.max_step is None else cfg.max_step)
    return solve_paper_population_gf_optimized(W, b, lam, B, times, return_diagnostics=True, **{**options, **overrides})


def verify_floors(study):
    records, spectra = [], {}
    for cfg in study.models:
        lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
        weights = np.arange(1., cfg.r+1) ** (-2*study.constraint.c)
        theory = float(weights[cfg.rs:].sum()/weights.sum())
        spectrum = lam*B
        W = np.zeros((cfg.d, cfg.rs))
        count = min(cfg.r, cfg.rs)
        W[np.arange(count), np.arange(count)] = np.sqrt(cfg.rs*B[:count])
        b = float(np.dot(lam, np.sum(W*W, axis=1)/cfg.rs))
        attained = population_risk_and_gradients(W, b, lam, np.diag(B))[0]
        floor = identity(cfg)["rank_floor"]
        np.testing.assert_allclose([floor, attained, np.sum(spectrum[cfg.rs:]**2)], theory, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(np.sum(spectrum**2), 1., rtol=1e-14)
        assert np.count_nonzero(B) == cfg.r
        if cfg.d in spectra:
            np.testing.assert_allclose(spectrum, spectra[cfg.d], rtol=1e-14, atol=1e-15)
        spectra[cfg.d] = spectrum
        records.append({**identity(cfg), "independent_floor": theory, "attainable_dense_floor": attained})
    return pd.DataFrame(records)


def stage_metadata(study, name):
    return dict(stage=name, status="running", created_utc=datetime.now(timezone.utc).isoformat(),
                code=_code_version(), study_fingerprint=study.fingerprint,
                environment=dict(python=platform.python_version(), platform=platform.platform(),
                                 numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__),
                threads={key: os.environ.get(key) for key in THREADS},
                initialization_rng="PCG64 / SeedSequence([base.seed,d,rs,replicate])",
                batch_rng="PCG64 / SeedSequence([sgd_seed,d,rs,replicate,0x534744,stream]); 0=covariates, 1=noise",
                pairing="W0,b0 and underlying standard-normal streams paired within d across beta/rates/batches/protocols; replicates independent",
                conventions="Unchanged: t=k*h; sample count=k*batch; noise-free population risk and each model's exact rank floor",
                gf_budget="GF consumes no samples; its budget-axis values are only drift guides evaluated at t=h*N/batch")


def run_comparisons(study, output):
    output = Path(output)
    if (output / "comparisons_metadata.json").exists():
        raise FileExistsError("Comparison stage already exists; use a fresh study directory")
    metadata = stage_metadata(study, "comparisons")
    _save_json(output / "comparisons_metadata.json", metadata)
    verify_floors(study).to_csv(output / "rank_floors.csv", index=False)
    start = perf_counter()
    n_completed = n_failed = 0
    max_dense_risk_error = max_dense_bias_error = 0.
    gf_diagnostics, checks = [], []
    hashes = {}
    try:
        with CSVLog(output / "trajectories.csv.gz") as raw, CSVLog(output / "runs.csv") as runs, CSVLog(output / "gf_trajectories.csv.gz") as gf_raw:
            for cfg in study.models:
                model = identity(cfg)
                conditions = [c for c in study.conditions if c["model_id"] == cfg.condition_id]
                grids = [SGDConfig(**c["sgd"]).saved_steps()*c["sgd"]["learning_rate"] for c in conditions]
                times = np.unique(np.concatenate(grids))
                lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
                dense_B = np.diag(B)
                for rep in range(study.spec["replicates"]):
                    W, b, init_seed = initial_state(cfg, rep)
                    state_hash = hashlib.sha256(W.tobytes()+np.float64(b).tobytes()).hexdigest()
                    key = (cfg.d, rep)
                    if key in hashes:
                        assert hashes[key] == state_hash, "Unmatched initialization across beta"
                    hashes[key] = state_hash
                    t, gf_risk, gf_bias, diag = gf_solve(cfg, W, b, lam, B, times)
                    assert np.isfinite(gf_risk).all() and np.isfinite(gf_bias).all()
                    assert np.min(gf_risk-model["rank_floor"]) >= -1e-12
                    gf_diagnostics.append({**model, "replicate": rep, **diag})
                    for j, time in enumerate(t):
                        gf_raw.write({**model, "replicate": rep, "time": time, "population_risk": gf_risk[j],
                                      "gap_to_floor": gf_risk[j]-model["rank_floor"], "bias_mismatch": gf_bias[j],
                                      "initial_state_sha256": state_hash})
                    if rep == 0:
                        _, tight_risk, tight_bias, _ = gf_solve(cfg, W, b, lam, B, times, method="DOP853", rtol=1e-13, atol=1e-15)
                        _, rk_risk, rk_bias, _ = gf_solve(cfg, W, b, lam, B, times, method="RK45", rtol=1e-13, atol=1e-15)
                        checks.append({**model, "replicate": rep,
                                       "default_vs_tight_risk": float(np.max(np.abs(gf_risk-tight_risk))),
                                       "default_vs_tight_bias": float(np.max(np.abs(gf_bias-tight_bias))),
                                       "tight_cross_method_risk": float(np.max(np.abs(rk_risk-tight_risk))),
                                       "tight_cross_method_bias": float(np.max(np.abs(rk_bias-tight_bias)))})
                        np.testing.assert_allclose(rk_risk, tight_risk, rtol=1e-8, atol=1e-10)
                        np.testing.assert_allclose(rk_bias, tight_bias, rtol=1e-8, atol=1e-9)
                    for c in conditions:
                        scfg = SGDConfig(**c["sgd"])
                        trace = []
                        failure_step = error = None
                        tick = perf_counter()
                        result = None
                        try:
                            result = solve_minibatch_sgd(W, b, lam, B, scfg, replicate=rep, delta=cfg.delta,
                                                        risk_evaluator=cfg.risk_evaluator, observer=lambda *point: trace.append(point))
                        except SGDStabilityError as exc:
                            failure_step, error = exc.step, str(exc)
                        seconds = perf_counter()-tick
                        factor = study.spec["stability"]["explosion_factor"]
                        status = classify_trace(trace, failure_step, scfg.steps, factor)
                        if failure_step is None:
                            n_completed += 1
                            dense_risk, _, _, dense_bias = population_risk_and_gradients(result.final_W, result.final_b, lam, dense_B)
                            max_dense_risk_error = max(max_dense_risk_error, abs(result.risks[-1]-dense_risk))
                            max_dense_bias_error = max(max_dense_bias_error, abs(result.bias_mismatch[-1]-dense_bias))
                            np.testing.assert_allclose([result.risks[-1], result.bias_mismatch[-1]], [dense_risk, dense_bias], rtol=1e-12, atol=1e-14)
                        else:
                            n_failed += 1
                        common = {**model, "condition_id": c["condition_id"], "protocol": c["protocol"], "replicate": rep,
                                  "learning_rate": scfg.learning_rate, "batch_size": scfg.batch_size}
                        for step, risk, bias in trace:
                            time, samples = step*scfg.learning_rate, step*scfg.batch_size
                            j = int(np.searchsorted(times, time))
                            assert j < len(times) and times[j] == time
                            gap, gf_gap = risk-model["rank_floor"], gf_risk[j]-model["rank_floor"]
                            assert gap >= -1e-12
                            raw.write({**common, "step": step, "time": time, "samples": samples,
                                       "progress": time if c["protocol"] == "fixed_time" else samples,
                                       "population_risk": risk, "gap_to_floor": gap, "bias_mismatch": bias,
                                       "gf_population_risk": gf_risk[j], "gf_gap_to_floor": gf_gap,
                                       "gf_bias_mismatch": gf_bias[j], "risk_error": risk-gf_risk[j],
                                       "gap_error": gap-gf_gap, "bias_error": bias-gf_bias[j], "run_status": status})
                        sx, sn = batch_seed_sequences(scfg.seed, cfg.d, cfg.rs, rep)
                        runs.write({**common, "status": status, "steps_planned": scfg.steps,
                                    "samples_planned": c["samples"], "time_planned": c["final_time"],
                                    "last_saved_step": trace[-1][0], "initial_risk": trace[0][1],
                                    "maximum_saved_risk": max(point[1] for point in trace),
                                    "final_risk": trace[-1][1] if failure_step is None else None,
                                    "final_gap": trace[-1][1]-model["rank_floor"] if failure_step is None else None,
                                    "failure_step": failure_step, "error": error, "seconds": seconds,
                                    "risk_seconds": result.diagnostics["risk_seconds"] if result else None,
                                    "initial_state_sha256": state_hash, "initial_seed_sequence": json.dumps(init_seed),
                                    "data_seed_sequence": json.dumps(sx), "noise_seed_sequence": json.dumps(sn)})
                    if (rep+1) % 8 == 0 or rep+1 == study.spec["replicates"]:
                        progress = dict(d=cfg.d, beta=cfg.beta, replicates_complete=rep+1,
                                        sgd_runs_complete=n_completed, nonfinite_runs=n_failed, elapsed_seconds=perf_counter()-start)
                        _save_json(output / "progress.json", progress)
                        print(f"Comparisons d={cfg.d}, beta={cfg.beta:g}: {rep+1}/{study.spec['replicates']} replicates; {n_failed} nonfinite", flush=True)
        pd.DataFrame(gf_diagnostics).to_csv(output / "gf_diagnostics.csv", index=False)
        pd.DataFrame(checks).to_csv(output / "reference_checks.csv", index=False)
        metadata.update(status="complete", completed_runs=n_completed, nonfinite_runs=n_failed,
                        gf_runs=len(gf_diagnostics), reference_rtol=1e-13, reference_atol=1e-15,
                        max_dense_risk_difference=max_dense_risk_error,
                        max_dense_bias_difference=max_dense_bias_error, reference_scope="replicate 0 at each d/beta; tight RK45 and DOP853 vs default GF")
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata.update(elapsed_seconds=perf_counter()-start, peak_rss_mib=rss_mib())
        _save_json(output / "comparisons_metadata.json", metadata)


def run_stability(study, output):
    output = Path(output)
    if (output / "stability_metadata.json").exists():
        raise FileExistsError("Stability stage already exists; use a fresh study directory")
    s = study.spec["stability"]
    metadata = stage_metadata(study, "stability")
    metadata.update(classification=f"nonfinite numerical failure, else peak risk > {s['explosion_factor']}*max(1, initial risk), else stable_observed",
                    caveat="Operational finite-window categories; stable_observed is not an accuracy or long-time stability guarantee",
                    observation="Every SGD update; checkpoints share the SAME trajectory and are not independent trials",
                    representative_selection="replicate 0 plus first observed example of each primary category at each checkpoint per condition; illustrative only")
    _save_json(output / "stability_metadata.json", metadata)
    n_records = 0
    start = perf_counter()
    try:
        with CSVLog(output / "stability_traces.csv.gz") as traces, CSVLog(output / "stability_runs.csv.gz") as outcomes:
            for cfg in study.models:
                model = identity(cfg)
                lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
                for h in s["learning_rates"]:
                    for batch in s["batch_sizes"]:
                        scfg = SGDConfig(learning_rate=h, batch_size=batch, steps=s["steps"], save_every=1,
                                         seed=study.spec["sgd_seed"], noise_std=study.spec["noise_std"])
                        seen = set()
                        for rep in range(s["replicates"]):
                            W, b, init_seed = initial_state(cfg, rep)
                            state_hash = hashlib.sha256(W.tobytes()+np.float64(b).tobytes()).hexdigest()
                            trace = []
                            failure_step = error = None
                            tick = perf_counter()
                            with warnings.catch_warnings(record=True) as observed_warnings:
                                try:
                                    solve_minibatch_sgd(W, b, lam, B, scfg, replicate=rep, delta=cfg.delta,
                                                       risk_evaluator=cfg.risk_evaluator, observer=lambda *point: trace.append(point))
                                except SGDStabilityError as exc:
                                    failure_step, error = exc.step, str(exc)
                            seconds = perf_counter()-tick
                            primary = [(k, classify_trace(trace, failure_step, k, s["explosion_factor"])) for k in s["checkpoints"]]
                            selected = rep == 0 or any(key not in seen for key in primary)
                            seen.update(primary)
                            common = {**model, "learning_rate": h, "batch_size": batch, "replicate": rep}
                            if selected:
                                for step, risk, bias in trace:
                                    traces.write({**common, "step": step, "time": step*h, "samples": step*batch,
                                                  "population_risk": risk, "gap_to_floor": risk-model["rank_floor"],
                                                  "bias_mismatch": bias, "failure_step": failure_step,
                                                  "final_status": primary[-1][1]})
                            for factor in s["sensitivity_factors"]:
                                cutoff = factor*max(1., trace[0][1])
                                crossings = [point[0] for point in trace if point[1] > cutoff]
                                for k in s["checkpoints"]:
                                    prefix = [point for point in trace if point[0] <= k]
                                    outcomes.write({**common, "checkpoint": k, "time_horizon": k*h,
                                                    "samples_horizon": k*batch, "explosion_factor": factor,
                                                    "status": classify_trace(trace, failure_step, k, factor),
                                                    "initial_risk": trace[0][1], "maximum_observed_risk": max(p[1] for p in prefix),
                                                    "checkpoint_risk": prefix[-1][1] if prefix[-1][0] == k else None,
                                                    "first_crossing_step": crossings[0] if crossings and crossings[0] <= k else None,
                                                    "failure_step": failure_step, "error": error,
                                                    "seconds_full_run": seconds, "initial_state_sha256": state_hash,
                                                    "initial_seed_sequence": json.dumps(init_seed),
                                                    "bias_step_warning": bool(observed_warnings)})
                                    n_records += 1
                print(f"Stability d={cfg.d}, beta={cfg.beta:g}: all rates, batches and {s['replicates']} replicates complete", flush=True)
        metadata.update(status="complete", unique_runs=len(study.models)*len(s["learning_rates"])*len(s["batch_sizes"])*s["replicates"],
                        checkpoint_threshold_records=n_records)
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata.update(elapsed_seconds=perf_counter()-start, peak_rss_mib=rss_mib())
        _save_json(output / "stability_metadata.json", metadata)


def read_frame(path):
    frame = pd.read_csv(path)
    converters = {name: lambda v: float(v) if v else np.nan for name in frame.select_dtypes("float").columns}
    del frame
    return pd.read_csv(path, converters=converters)


def summarize_study(study, output):
    start = perf_counter()
    output = Path(output)
    for name in ("comparisons", "stability"):
        meta = json.loads((output / f"{name}_metadata.json").read_text())
        if meta["status"] != "complete" or meta["study_fingerprint"] != study.fingerprint:
            raise ValueError("Both study stages must finish before reporting")
    raw = read_frame(output / "trajectories.csv.gz")
    runs = read_frame(output / "runs.csv")
    n = study.spec["replicates"]
    keys = ["condition_id", "model_id", "protocol", "d", "r", "rs", "alpha", "beta", "learning_rate", "batch_size", "rank_floor"]
    metrics = ["population_risk", "gap_to_floor", "bias_mismatch", "gf_population_risk", "gf_gap_to_floor", "risk_error", "gap_error", "bias_error"]
    records = []
    for group_key, g in raw.groupby(keys+["progress"], sort=False):
        row = dict(zip(keys+["progress"], group_key))
        if g.replicate.duplicated().any():
            raise ValueError("Duplicate replicate at a condition/progress point")
        row.update(time=float(g.time.iloc[0]), samples=int(g.samples.iloc[0]))
        for metric in metrics:
            stats = mean_interval(g[metric], n)
            row.update({f"{metric}_{key}": value for key, value in stats.items() if key not in ("n", "n_planned")})
        row.update(n_available=len(g), n_planned=n)
        records.append(row)
    summary = pd.DataFrame(records)
    summary.to_csv(output / "summary.csv.gz", index=False)
    # Use planned endpoints, never the last available point of a failed run.
    endpoint_rows = raw.merge(runs[["condition_id", "replicate", "steps_planned"]], on=["condition_id", "replicate"], validate="many_to_one")
    endpoint_rows = endpoint_rows[endpoint_rows.step == endpoint_rows.steps_planned]
    endpoints = []
    for c in study.conditions:
        g = endpoint_rows[endpoint_rows.condition_id == c["condition_id"]]
        cfg, scfg = SimulationConfig(**c["model"]), SGDConfig(**c["sgd"])
        row = {**identity(cfg), "condition_id": c["condition_id"], "protocol": c["protocol"],
               "learning_rate": scfg.learning_rate, "batch_size": scfg.batch_size,
               "time": c["final_time"], "samples": c["samples"], "n_available": len(g), "n_planned": n}
        for metric in metrics:
            row.update({f"{metric}_{key}": value for key, value in mean_interval(g[metric], n).items() if key not in ("n", "n_planned")})
        endpoints.append(row)
    endpoints = pd.DataFrame(endpoints)
    endpoints.to_csv(output / "endpoint_summary.csv", index=False)
    # Trajectory errors are computed per independent replicate before averaging.
    # Every protocol has a fixed observation grid, including its initial point.
    trajectory_rows = []
    for c in study.conditions:
        cfg, scfg = SimulationConfig(**c["model"]), SGDConfig(**c["sgd"])
        observed = raw[raw.condition_id == c["condition_id"]]
        for rep, g in observed.groupby("replicate", sort=False):
            if not np.array_equal(g.step.to_numpy(), scfg.saved_steps()):
                continue  # Partial paths must not become full-horizon RMSEs.
            trajectory_rows.append({**identity(cfg), "condition_id": c["condition_id"],
                "protocol": c["protocol"], "learning_rate": scfg.learning_rate,
                "batch_size": scfg.batch_size, "replicate": rep, "saved_points": len(g),
                "risk_rmse": float(np.sqrt(np.mean(g.risk_error.to_numpy()**2))),
                "bias_rmse": float(np.sqrt(np.mean(g.bias_error.to_numpy()**2)))})
    error_columns = keys+["replicate", "saved_points", "risk_rmse", "bias_rmse"]
    errors = pd.DataFrame(trajectory_rows, columns=error_columns)
    errors.to_csv(output/"trajectory_errors.csv.gz", index=False)
    error_summary = []
    for row in endpoints[keys+["time", "samples"]].to_dict("records"):
        g = errors[errors.condition_id == row["condition_id"]]
        row.update(n_available=len(g), n_planned=n)
        for metric in ("risk_rmse", "bias_rmse"):
            row.update({f"{metric}_{key}": value for key, value in mean_interval(g[metric], n).items()
                        if key not in ("n", "n_planned")})
        error_summary.append(row)
    pd.DataFrame(error_summary).to_csv(output/"trajectory_error_summary.csv", index=False)
    # Paired beta contrasts at equal axis/budget/rate/batch and initialization.
    contrasts = []
    beta_ref = study.constraint.beta_values[0]
    contrast_keys = ["protocol", "d", "r", "rs", "learning_rate", "batch_size"]
    for key in runs[contrast_keys].drop_duplicates().itertuples(index=False, name=None):
        selected = np.logical_and.reduce([endpoint_rows[name].eq(value) for name, value in zip(contrast_keys, key)])
        group = endpoint_rows[selected]
        baseline = group[group.beta == beta_ref]
        for beta in study.constraint.beta_values[1:]:
            other = group[group.beta == beta]
            paired = other.merge(baseline, on="replicate", suffixes=("", "_baseline"), validate="one_to_one")
            for metric in ("population_risk", "gap_to_floor", "gf_population_risk", "gf_gap_to_floor"):
                stats = mean_interval(paired[metric]-paired[metric+"_baseline"], n)
                contrasts.append({**dict(zip(contrast_keys, key)), "beta": beta, "baseline_beta": beta_ref,
                                  "metric": metric, **stats})
    pd.DataFrame(contrasts).to_csv(output / "paired_beta_contrasts.csv", index=False)
    stability = read_frame(output / "stability_runs.csv.gz")
    probabilities = []
    group_keys = ["d", "r", "rs", "alpha", "beta", "learning_rate", "batch_size", "checkpoint", "explosion_factor"]
    for key, group in stability.groupby(group_keys, sort=False):
        assert len(group) == study.spec["stability"]["replicates"] and not group.replicate.duplicated().any()
        for status in STATUSES:
            count = int((group.status == status).sum())
            low, high = wilson_interval(count, len(group))
            probabilities.append({**dict(zip(group_keys, key)), "status": status, "count": count, "n": len(group),
                                  "probability": count/len(group), "wilson95_low": low, "wilson95_high": high})
    pd.DataFrame(probabilities).to_csv(output / "stability_probabilities.csv.gz", index=False)
    transitions = []
    primary = stability[stability.explosion_factor == study.spec["stability"]["explosion_factor"]]
    transition_keys = [k for k in group_keys if k not in ("checkpoint", "explosion_factor")]
    checkpoints = study.spec["stability"]["checkpoints"]
    order = dict(zip(STATUSES, range(3)))
    for key, group in primary.groupby(transition_keys, sort=False):
        table = group.pivot(index="replicate", columns="checkpoint", values="status")
        for earlier, later in zip(checkpoints[:-1], checkpoints[1:]):
            assert all(order[b] >= order[a] for a, b in zip(table[earlier], table[later]))
            for before in STATUSES:
                denominator = int((table[earlier] == before).sum())
                for after in STATUSES:
                    count = int(((table[earlier] == before) & (table[later] == after)).sum())
                    low, high = wilson_interval(count, denominator) if denominator else (np.nan, np.nan)
                    transitions.append({**dict(zip(transition_keys, key)), "from_step": earlier, "to_step": later,
                                        "from_status": before, "to_status": after, "count": count,
                                        "n_from_status": denominator, "n_total": len(table),
                                        "conditional_fraction": count/denominator if denominator else np.nan,
                                        "wilson95_low": low, "wilson95_high": high})
    pd.DataFrame(transitions).to_csv(output / "stability_transitions.csv.gz", index=False)
    timings = runs.groupby(["protocol", "d"], as_index=False).agg(
        sgd_seconds=("seconds", "sum"), risk_seconds=("risk_seconds", "sum"), runs=("replicate", "size"),
        updates_planned=("steps_planned", "sum"), samples_planned=("samples_planned", "sum"))
    timings = timings.merge(pd.read_csv(output / "runtime_projection.csv"), on=["protocol", "d"], validate="one_to_one")
    timings.to_csv(output / "runtime_actual_vs_pilot.csv", index=False)
    _save_json(output / "analysis_metadata.json", dict(code=_code_version(), confidence_level=.95,
               elapsed_seconds=perf_counter()-start, peak_rss_mib=rss_mib(),
               trajectory_errors="Per-replicate RMS over each protocol's saved grid, including t=0; incomplete paths excluded and unconditional summaries suppressed",
               mean_intervals="pointwise Student-t; paired errors/contrasts use per-replicate differences",
               missingness="Unconditional mean/CI suppressed unless all planned replicates are available; mean_available retains conditional descriptive evidence",
               stability_intervals="Marginal Wilson 95% intervals, not simultaneous over categories or settings",
               dependence="Paired settings and repeated checkpoints are not additional independent replicates",
               claims="Descriptive finite-dimensional finite-horizon evidence; no scaling-law fitting"))
    return summary, endpoints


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
        if args.phase in ("comparisons", "all"):
            run_comparisons(study, output)
        if args.phase in ("stability", "all"):
            run_stability(study, output)
        if args.phase in ("report", "all"):
            summarize_study(study, output)
            from scripts.plot_sgd_spectral import plot_study
            plot_study(study, output)


if __name__ == "__main__":
    main()
