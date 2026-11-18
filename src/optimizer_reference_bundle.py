"""Save matched population GF observables alongside an Optimizer Explorer run."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from . import optimizer_gf
from .experiment_config import finite_number, positive_integer
from .model_centering import ModelCentering


GF_DEFAULTS = dict(enabled=False, time_max=1., points=41, delta=.05, rtol=1e-8, atol=1e-10,
                   max_internal_steps=100_000)
METRICS = ("population_risk", "feature_risk", "gap_to_floor", "bias_mismatch", "bias_risk")
CONDITION = ["label", "algorithm", "centering_mode", "bias_initialization"]
IDENTITY = [*CONDITION, "field", "clock", "bias_speed"]
COORDINATES = ["point", "gf_time", "step", "samples"]
NUMERIC_FAILURES = (ValueError, RuntimeError, FloatingPointError, OverflowError, np.linalg.LinAlgError)


def validate_reference(settings):
    if not isinstance(settings, dict) or set(settings) - set(GF_DEFAULTS):
        raise ValueError("gf_reference must be an object containing recognized reference settings")
    options = {**GF_DEFAULTS, **settings}
    if type(options["enabled"]) is not bool:
        raise ValueError("gf_reference.enabled must be a boolean")
    positive_integer("gf_reference.points", options["points"], minimum=2)
    positive_integer("gf_reference.max_internal_steps", options["max_internal_steps"])
    for key in ("time_max", "delta", "rtol", "atol"):
        options[key] = finite_number("gf_reference." + key, options[key], strict=True)
    if options["rtol"] < 100 * np.finfo(float).eps:
        raise ValueError("gf_reference.rtol is below SciPy's float64 minimum (100 * eps)")
    return options


def initial_fingerprints(W, b):
    weights = W.tobytes()
    weight_hash = sha256(weights).hexdigest()
    state_hash = weight_hash if b is None else sha256(weights + np.float64(b).tobytes()).hexdigest()
    return weight_hash, state_hash


def _plans(cfg, optimizer_summary, rs):
    """Build each arm's sampling grid, including the planned endpoint after any optimizer failures."""
    plans = {}
    for entry in cfg["optimizers"]:
        label = entry["label"]
        steps = optimizer_summary.loc[optimizer_summary.label == label, "step"].to_numpy()
        field = "joint" if entry["centering_mode"] == "trainable_bias" else "centered"
        identity = {key: entry[key] for key in CONDITION}
        identity.update(field=field, clock=None, bias_speed=None)
        coordinates, error = [], ""
        try:
            clock, times, speed = optimizer_gf.plan_reference(entry, rs, steps, cfg["gf_reference"])
            identity.update(clock=clock, bias_speed=speed)
            for point, t in enumerate(times):
                step = int(steps[point]) if clock == "sgd_time" else None
                samples = step * entry["batch_size"] if step is not None else None
                coordinates.append(dict(point=point, gf_time=t, step=step, samples=samples))
        except NUMERIC_FAILURES as exc:
            error = str(exc)
        plans[label] = (identity, coordinates, error)
    return plans


def save_references(output, cfg, model, lam, teacher, floor, runs, optimizer_summary, statistics):
    """Solve once per distinct field, initial state and bias speed within each replicate."""
    options = cfg["gf_reference"]
    plans = _plans(cfg, optimizer_summary, model.rs)
    sources = {(row["replicate"], row["label"]): row for row in runs}
    paths, references = [], []
    integrations = 0
    for rep in range(model.replicates):
        groups = {}
        for label, (identity, coords, plan_error) in plans.items():
            source = sources[rep, label]
            fingerprints = {key: source[key] for key in ("initial_weight_sha256", "initial_state_sha256",
                                                          "initial_seed_sequence")}
            row = dict(**identity, **fingerprints, replicate=rep, rank_floor=floor, reference_id=None,
                       status="failed", error=plan_error, planned_points=len(coords), saved_points=0)
            references.append(row)
            if not plan_error:
                key = (row["initial_state_sha256"], row["field"], row["bias_speed"])
                groups.setdefault(key, []).append(row)

        for group_index, group in enumerate(groups.values()):
            reference_id = f"rep{rep}_gf{group_index}"
            for row in group:
                row["reference_id"] = reference_id
            first = group[0]
            strategy = ModelCentering.resolve(first["centering_mode"], first["bias_initialization"])
            times = np.unique([p["gf_time"] for row in group for p in plans[row["label"]][1]])
            error = ""
            try:
                W, b, seed = strategy.initialize(model, rep, lam)
                weight_hash, state_hash = initial_fingerprints(W, b)
                if any(row["initial_weight_sha256"] != weight_hash or row["initial_state_sha256"] != state_hash
                       or row["initial_seed_sequence"] != json.dumps(seed) for row in group):
                    raise ValueError("GF initial state or seed differs from its paired optimizer")
                integrations += 1
                values = optimizer_gf.solve_reference(
                    W, b, lam, teacher, times, bias_speed=first["bias_speed"], evaluator=model.risk_evaluator,
                    rtol=options["rtol"], atol=options["atol"], max_internal_steps=options["max_internal_steps"])
            except optimizer_gf.PopulationGFError as exc:
                # A longer request on this same orbit can outlive the integration
                # budget while shorter arms already have their complete paths.
                values, error = exc.partial, str(exc)
            except NUMERIC_FAILURES as exc:
                for row in group:
                    row["error"] = str(exc)
                continue
            for row in group:
                identity, coords, _ = plans[row["label"]]
                indices = np.searchsorted(times, [point["gf_time"] for point in coords])
                n = int(np.searchsorted(indices, len(values["population_risk"])))
                row.update(saved_points=n, status="complete" if n == len(coords) else "failed",
                           error="" if n == len(coords) else error)
                for point, i in zip(coords[:n], indices[:n]):
                    measured = {metric: series[i] for metric, series in values.items()}
                    paths.append(dict(**identity, **point, **measured, replicate=rep, rank_floor=floor,
                                      reference_id=reference_id, gap_to_floor=measured["population_risk"] - floor))

    trajectory = pd.DataFrame(paths, columns=[*IDENTITY, "replicate", "reference_id", "rank_floor",
                                               *COORDINATES, *METRICS])
    cohorts = {key: cohort for key, cohort in trajectory.groupby(["label", "point"], sort=False)}
    summary = []
    for label, (identity, coords, _) in plans.items():
        for point in coords:
            cohort = cohorts.get((label, point["point"]))
            row = dict(**identity, **point, n_available=len(cohort) if cohort is not None else 0,
                       n_planned=model.replicates)
            for metric in METRICS:
                estimates = statistics(cohort[metric] if cohort is not None else [], model.replicates)
                row.update(zip((metric + suffix for suffix in ("_mean", "_low", "_high", "_sd")), estimates))
            summary.append(row)
    summary_columns = [*IDENTITY, *COORDINATES, "n_available", "n_planned",
                       *(m + s for m in METRICS for s in ("_mean", "_low", "_high", "_sd"))]
    trajectory.to_csv(output / "gf_trajectories.csv", index=False)
    pd.DataFrame(summary, columns=summary_columns).to_csv(output / "gf_summary.csv", index=False)
    pd.DataFrame(references).to_csv(output / "gf_runs.csv", index=False)
    failed = sum(row["status"] != "complete" for row in references)
    status = "complete" if failed == 0 else "failed" if failed == len(references) else "partial"
    return dict(status=status, runs=len(references), failed_runs=failed, integrations=integrations, solver="RK45",
                teacher_diagonal_sha256=sha256(teacher.tobytes()).hexdigest(),
                covariance_diagonal_sha256=sha256(lam.tobytes()).hexdigest(),
                clock="sgd_time uses t = step * lr / rs and joint bias_speed = rs * bias_lr / lr. "
                      "reference_time uses an independent population GF horizon and joint bias_speed = 1 / delta.",
                uncertainty="Pointwise 95% Student t across all matched initializations; intervals require >=2.")
