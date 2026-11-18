"""Run a fresh-batch optimizer comparison: python -m src.optimizer_experiments CONFIG."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import re
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .dgps import make_diagonal_spectrum
from .experiment_config import SimulationConfig, positive_integer, finite_number
from .experiments import _code_version, _save_json
from .metrics import rank_risk_floor
from .model_centering import BIAS_INITIALIZATIONS, ModelCentering
from .optimizer_reference_bundle import GF_DEFAULTS, initial_fingerprints, save_references, validate_reference
from .optimizers import Optimizer, OptimizerConfig
from .risk import population_risk
from .sgd import batch_seed_sequences, sample_batch

MODEL_DEFAULTS = dict(d=16, r=None, rs=4, alpha=.35, beta=.35, seed=20261118,
                      initialization_std="paper", bias_initialization="normal",
                      risk_evaluator="auto", replicates=3)
DEFAULTS = dict(study_id="optimizer_experiment", protocol="steps", budget=64,
                save_every=4, data_seed=90210, noise_std=0.)
METRICS = ("population_risk", "gap_to_floor", "feature_risk", "bias_risk", "bias", "bias_mismatch", "elapsed_seconds")
OBS_FIELDS = ["label", "algorithm", "centering_mode", "bias_initialization", "lr",
              "replicate", "rank_floor", "step", "samples", *METRICS]


def simulation_config(model):
    """Pass only shared Gaussian model fields to the original simulation config."""
    values = {k: v for k, v in model.items() if k != "centering_mode"}
    if values.get("bias_initialization") == "balanced":
        values["bias_initialization"] = "zero"  # ModelCentering computes b from the sampled W.
    return SimulationConfig(**values)


def validate(spec):
    """Resolve one shared model and independent, labelled algorithm settings."""
    if not isinstance(spec, dict) or set(spec) - (set(DEFAULTS) | {"model", "optimizers", "gf_reference"}):
        raise ValueError("Unexpected optimizer experiment field")
    cfg = {**DEFAULTS, **spec}
    if "gf_reference" in spec:
        cfg["gf_reference"] = validate_reference(spec["gf_reference"])
    if not isinstance(cfg["study_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cfg["study_id"]):
        raise ValueError("study_id must be a filename-safe identifier")
    if cfg["protocol"] not in ("steps", "samples"):
        raise ValueError("protocol must be steps or samples")
    for name in ("budget", "save_every", "data_seed"):
        positive_integer(name, cfg[name], minimum=0 if name == "data_seed" else 1)
    finite_number("noise_std", cfg["noise_std"])
    if cfg["noise_std"] > np.sqrt(np.finfo(float).max):
        raise ValueError("noise variance must be finite")
    model = spec.get("model", {})
    if not isinstance(model, dict) or set(model) - (set(MODEL_DEFAULTS) | {"centering_mode"}):
        raise ValueError("Unknown optimizer model field")
    mode = model.get("centering_mode", "trainable_bias")
    init = model.get("bias_initialization", MODEL_DEFAULTS["bias_initialization"])
    if init not in BIAS_INITIALIZATIONS:
        raise ValueError(f"bias_initialization must be one of {BIAS_INITIALIZATIONS}")
    ModelCentering.resolve(mode, init)
    shared = simulation_config({**MODEL_DEFAULTS, **model}).to_dict()
    cfg["model"] = {k: shared[k] for k in MODEL_DEFAULTS}
    cfg["model"]["bias_initialization"] = init
    if "centering_mode" in model:
        cfg["model"]["centering_mode"] = mode
    entries = cfg.get("optimizers")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Select at least one optimizer")
    conditions = []
    labels = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each optimizer must be a labelled settings object")
        params = entry.copy()
        label = params.pop("label", params.get("algorithm"))
        if not isinstance(label, str) or not label.strip() or label in labels:
            raise ValueError("Optimizer labels must be nonempty and unique")
        labels.add(label)
        strategy = ModelCentering.resolve(params.pop("centering_mode", mode),
                                          params.pop("bias_initialization", init))
        batch = params.pop("batch_size", 32)
        positive_integer("batch_size", batch)
        if cfg["protocol"] == "samples" and cfg["budget"] % batch:
            raise ValueError(f"Sample budget must be divisible by batch size for {label}")
        try:
            settings = OptimizerConfig(**params)
        except TypeError as exc:
            raise ValueError(f"Invalid settings for {label}: {exc}") from exc
        conditions.append({"label": label, "batch_size": batch, **asdict(settings),
                           "centering_mode": strategy.mode, "bias_initialization": strategy.bias_initialization})
    cfg["optimizers"] = conditions
    return cfg


def _condition(entry, model):
    settings = entry.copy()
    batch = settings.pop("batch_size")
    label = settings.pop("label")
    strategy = ModelCentering.resolve(settings.pop("centering_mode", model.get("centering_mode", "trainable_bias")),
                                      settings.pop("bias_initialization", model["bias_initialization"]))
    return label, batch, OptimizerConfig(**settings), strategy


def planned_steps(config, batch):
    return config["budget"] if config["protocol"] == "steps" else config["budget"] // batch


def _trajectory(cfg, model, entry, rep, lam, teacher, floor):
    label, batch, settings, strategy = _condition(entry, cfg["model"])
    steps = planned_steps(cfg, batch)
    W, b, init_seed = strategy.initialize(model, rep, lam)
    weight_hash, state_hash = initial_fingerprints(W, b)
    sx, sn = batch_seed_sequences(cfg["data_seed"], model.d, model.rs, rep)
    rng_x, rng_noise = (np.random.default_rng(np.random.SeedSequence(s)) for s in (sx, sn))
    engine = Optimizer(settings, W.shape)
    identity = dict(label=label, algorithm=settings.algorithm, centering_mode=strategy.mode,
                    bias_initialization=strategy.bias_initialization, lr=settings.lr, replicate=rep, rank_floor=floor)
    records = []
    peak = initial_risk = np.nan
    first_crossing = failure = None
    error = ""
    status = "bounded_finite"
    started = perf_counter()
    last_finite = -1
    for step in range(steps + 1):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if step:
                    X, y = sample_batch(rng_x, rng_noise, batch, lam, teacher, cfg["noise_std"])
                    loss, gradient, bias_gradient = strategy.batch_gradients(W, b, X, y, lam)
                    if not np.isfinite(loss):
                        raise FloatingPointError("nonfinite mini-batch loss")
                    if bias_gradient is None:
                        engine.step_matrix(W, gradient)
                    else:
                        b = engine.step(W, b, gradient, bias_gradient)
                # At a balanced initialization the bias equals the population trace
                # by construction. Other joint states use the measured mismatch.
                risk_bias = None if step == 0 and strategy.bias_initialization == "balanced" else b
                risk, bias, feature = population_risk(W, risk_bias, lam, teacher, evaluator=model.risk_evaluator,
                                                      return_feature=True)
                if not np.isfinite([risk, bias, feature]).all():
                    raise FloatingPointError("nonfinite risk or bias mismatch")
            if step == 0:
                peak = initial_risk = risk
            peak = max(peak, risk)
            if first_crossing is None and risk / max(1., initial_risk) > 10.:
                first_crossing, status = step, "exploding_finite"
            last_finite = step
            last_point = dict(**identity, step=step, samples=step*batch,
                              population_risk=risk, gap_to_floor=risk-floor,
                              feature_risk=feature, bias_risk=.5*bias*bias,
                              bias=b if b is not None else np.nan, bias_mismatch=bias, elapsed_seconds=perf_counter()-started)
            if step == steps or step % cfg["save_every"] == 0:
                records.append(last_point)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            failure, error = step, str(exc)
            status = "numerical_failure" if isinstance(exc, np.linalg.LinAlgError) else "nonfinite"
            break
    # Retain the most recent finite measurement even if failure was between saves.
    if last_finite >= 0 and records[-1]["step"] != last_finite:
        records.append(last_point)
    run = dict(**identity, batch_size=batch, steps_planned=steps, samples_planned=steps*batch,
               last_finite_step=last_finite, failure_step=failure, error=error, status=status,
               initial_risk=initial_risk, peak_risk=peak, first_crossing_step=first_crossing,
               elapsed_seconds=perf_counter()-started, initial_state_sha256=state_hash, initial_weight_sha256=weight_hash,
               initial_seed_sequence=json.dumps(init_seed), data_seed_sequence=json.dumps(sx),
               noise_seed_sequence=json.dumps(sn))
    return records, run


def _statistics(values, n):
    """Complete-cohort t interval. Scale before squaring finite extreme values."""
    if len(values) != n:
        return np.nan, np.nan, np.nan, np.nan
    arr = np.asarray(values, dtype=float)
    magnitude = float(np.max(np.abs(arr)))
    if magnitude == 0.:
        return (0., 0., 0., 0.) if n > 1 else (0., np.nan, np.nan, np.nan)
    # Keep ordinary inputs in their original units. Rescale very small inputs
    # before squaring residuals, and large inputs before accumulating variances.
    scale = magnitude if magnitude < np.sqrt(np.finfo(float).tiny) else max(magnitude, 1.)
    scaled = arr / scale
    center = np.mean(scaled)
    if n < 2:
        return center*scale, np.nan, np.nan, np.nan
    sd = np.std(scaled, ddof=1)
    half = student_t.ppf(.975, n-1)*sd/np.sqrt(n)
    with np.errstate(over="ignore"):
        bounds = np.array([center-half, center+half]) * scale
    bounds[~np.isfinite(bounds)] = np.nan
    return center*scale, bounds[0], bounds[1], sd*scale


def _summaries(raw, config):
    reps = config["model"]["replicates"]
    entries = config["optimizers"]
    summary, paired = [], []
    endpoints = {}
    for entry in entries:
        batch, label = entry["batch_size"], entry["label"]
        last = planned_steps(config, batch)
        paths = raw[raw.label == label]
        groups = {k: g for k, g in paths.groupby("step")}
        for step in sorted({*range(0, last+1, config["save_every"]), last}):
            at = groups.get(step, paths.iloc[:0])
            row = dict(label=label, algorithm=entry["algorithm"], centering_mode=entry["centering_mode"],
                       bias_initialization=entry["bias_initialization"], lr=entry["lr"], step=step,
                       samples=step*batch, n_available=len(at), n_planned=reps)
            for metric in METRICS:
                row.update(zip((metric+s for s in ("_mean", "_low", "_high", "_sd")), _statistics(at[metric].dropna(), reps)))
            summary.append(row)
        endpoints[label] = paths[paths.step == last].set_index("replicate")
    pair_fields = ["label", "baseline", "metric", "n_available", "n_planned", "mean", "low", "high", "sd"]
    for baseline, label in combinations(endpoints, 2):
        for metric in METRICS:
            differences = (endpoints[label][metric] - endpoints[baseline][metric]).dropna()
            paired.append((label, baseline, metric, len(differences), reps, *_statistics(differences, reps)))
    return pd.DataFrame(summary), pd.DataFrame(paired, columns=pair_fields)


def run_experiment(spec, output=None):
    """Persist the input, numerical outcomes (including failures) and matched contrasts."""
    cfg = validate(spec)
    model = simulation_config(cfg["model"])
    lam, teacher = make_diagonal_spectrum(model.d, model.beta, model.alpha, model.r)
    floor = rank_risk_floor(model.d, model.beta, model.alpha, model.rs, model.r)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(output) if output is not None else Path("results/optimizers") / f"{cfg['study_id']}-{stamp}"
    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        torch_version = None
    meta = dict(schema="optimizer-explorer-v1", status="running", created=stamp, rank_floor=floor,
                code=_code_version(), python=platform.python_version(), platform=platform.platform(),
                numpy=np.__version__, scipy=version("scipy"), pandas=pd.__version__, torch=torch_version,
                blas_environment={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                            "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                centering="Model defaults can be overridden per labelled condition. Bias-free conditions skip the scalar optimizer.",
                risk_components="Total risk = feature_risk + bias_risk. bias_risk is half the squared signed mismatch. "
                                "For exact and oracle centering both errors are structurally zero and bias is missing.",
                clock="wall seconds from initial observation through sampling, updates and exact risk evaluation",
                uncertainty="pointwise 95% Student t across independent replicates; paired contrasts at planned endpoints; unrepresentable interval limits left blank",
                explosion="peak exact population risk across every update > 10*max(1,initial risk)")
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output/"metadata.json", meta)
    try:
        _save_json(output/"config.json", spec)
        _save_json(output/"resolved_config.json", cfg)
        observations, runs = [], []
        for rep in range(model.replicates):
            for entry in cfg["optimizers"]:
                points, result = _trajectory(cfg, model, entry, rep, lam, teacher, floor)
                observations.extend(points)
                runs.append(result)
        raw = pd.DataFrame(observations, columns=OBS_FIELDS)
        summary, paired = _summaries(raw, cfg)
        for name, table in (("trajectories", raw), ("runs", pd.DataFrame(runs)),
                            ("summary", summary), ("paired_endpoints", paired)):
            table.to_csv(output/f"{name}.csv", index=False)
        if cfg.get("gf_reference", {}).get("enabled"):
            meta["gf_reference"] = save_references(output, cfg, model, lam, teacher, floor, runs, summary, _statistics)
        meta.update(status="complete", runs=len(runs))
    except Exception as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        _save_json(output/"metadata.json", meta)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(run_experiment(json.loads(args.config.read_text()), args.output))
