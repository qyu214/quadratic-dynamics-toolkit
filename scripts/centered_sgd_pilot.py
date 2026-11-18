"""Paired online SGD pilot for the joint, population-centered, and oracle-raw models."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from scripts.lr_pilot import THREAD_VARS, model
from src.centered_sgd import balanced_bias, centered_batch_loss_and_gradient
from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig, finite_number, positive_integer
from src.experiments import _code_version, _save_json
from src.metrics import rank_risk_floor
from src.optimizers import Optimizer, OptimizerConfig
from src.risk import population_risk
from src.sgd import batch_loss_and_gradients, batch_seed_sequences, sample_batch
from src.sgd_experiments import initial_state
from src.sgd_reliability import classify_path

METHODS = ("joint", "centered", "oracle_raw")
RATES = (.008, .016, float(.016 * np.sqrt(2)), .032)
DIMS, BETAS = (16, 32), (0., .6)
HORIZON, REPLICATES = 256, 12
INIT_SEED, DATA_SEED = 67101, 67102
TIMING_SEEDS = (67103, 67104)
PROJECTED_LIMIT, WALL_LIMIT = 120., 180.
POINT_FIELDS = ("d", "beta", "method", "lr", "replicate", "step", "samples", "rank_floor",
                "population_risk", "feature_risk", "bias_risk", "bias_mismatch")


def scaled_spectrum(cfg, covariance_scale):
    """Scale Sigma and inversely scale H, preserving whitened teacher S and its rank floor."""
    scale = finite_number("covariance scale", covariance_scale, strict=True)
    lam, teacher = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    if scale == 1.:
        return lam, teacher
    return scale*lam, teacher/scale


def run_path(cfg, data_seed, method, lr, replicate, horizon, *, covariance_scale=1.):
    """Run one matched online path, retaining every finite state through the horizon."""
    if method not in METHODS:
        raise ValueError(f"Unknown SGD model {method!r}")
    positive_integer("horizon", horizon, minimum=4)
    positive_integer("replicate", replicate, minimum=0)
    positive_integer("data seed", data_seed, minimum=0)
    lr = finite_number("raw matrix rate", lr, strict=True)
    started = perf_counter()
    lam, teacher = scaled_spectrum(cfg, covariance_scale)
    floor = rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r)
    W, initial_b, init_sequence = initial_state(cfg, replicate)
    weight_hash = sha256(W.tobytes()).hexdigest()
    sx, sn = batch_seed_sequences(data_seed, cfg.d, cfg.rs, replicate)
    rng_x, rng_noise = (np.random.default_rng(s) for s in (sx, sn))
    joint = method == "joint"
    if joint:
        engine = Optimizer(OptimizerConfig(algorithm="sgd", lr=lr, bias_lr=lr*(1/cfg.delta)), W.shape)
        b = initial_b

    key = dict(d=cfg.d, beta=cfg.beta, method=method, lr=lr, replicate=replicate)
    rows = []
    failure = None
    reason = ""
    for step in range(horizon + 1):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if step:
                    X, y = sample_batch(rng_x, rng_noise, 1, lam, teacher, 0.)
                    if joint:
                        loss, grad, bias_grad = batch_loss_and_gradients(W, b, X, y)
                    else:
                        loss, grad = centered_batch_loss_and_gradient(W, X, y, lam, estimator=method)
                    if not np.isfinite(loss):
                        raise FloatingPointError("nonfinite mini-batch loss")
                    if joint:
                        b = engine.step(W, b, grad, bias_grad)
                    else:
                        W -= lr * grad
                        if not np.isfinite(W).all():
                            raise FloatingPointError("nonfinite weights")

                # Balanced risk directly evaluates the squared feature residual. Subtracting
                # the joint bias term from total risk can lose small feature differences.
                center = balanced_bias(W, lam)
                feature, _ = population_risk(W, center, lam, teacher, evaluator=cfg.risk_evaluator)
                if joint:
                    risk, mismatch = population_risk(W, b, lam, teacher, evaluator=cfg.risk_evaluator)
                else:
                    risk, mismatch = feature, 0.
                bias_risk = .5 * mismatch**2
                if not np.isfinite([risk, feature, bias_risk, mismatch]).all():
                    raise FloatingPointError("nonfinite risk observation")
            rows.append(dict(**key, step=step, samples=step, rank_floor=floor, population_risk=risk,
                             feature_risk=feature, bias_risk=bias_risk, bias_mismatch=mismatch))
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            failure = "numerical_failure" if isinstance(exc, np.linalg.LinAlgError) else "nonfinite"
            reason = str(exc)
            break

    result = dict(**key, rank_floor=floor, horizon=horizon, initial_weight_sha256=weight_hash,
                  initial_trainable_bias=initial_b if joint else None, initial_seed_sequence=json.dumps(init_sequence),
                  data_seed_sequence=json.dumps(sx), noise_seed_sequence=json.dumps(sn), error=reason)
    steps = [row["step"] for row in rows]
    for prefix, field in (("feature", "feature_risk"), ("total", "population_risk")):
        risks = [row[field] for row in rows]
        classification = classify_path(steps, risks, failure or "bounded_finite", horizon)
        if classification["complete"] and classification["finite_excursion"]:
            classification["status"] = "exploding_finite"
        result.update({prefix+"_"+k: v for k, v in classification.items()})
        if prefix == "total":
            for k in ("status", "complete", "nonfinite", "numerical_failure", "last_finite_step", "failure_step"):
                result[k] = classification[k]
    result["elapsed_seconds"] = perf_counter()-started
    return rows, result


def run(output):
    """Execute the fixed grid once with independent timing seeds and a wall-clock gate."""
    output = Path(output)
    threads = {name: os.environ.get(name) for name in THREAD_VARS}
    if any(value != "1" for value in threads.values()):
        raise ValueError("Set OpenBLAS, MKL, OMP and VECLIB thread counts to one")
    configs = [SimulationConfig(**model(d, beta, "standard"), seed=INIT_SEED, replicates=REPLICATES)
               for d, beta in product(DIMS, BETAS)]
    plan = dict(models=[cfg.to_dict() for cfg in configs], methods=METHODS, matrix_rates=RATES,
                matrix_rate_units="raw gradient multiplier eta", bias_rate="joint eta/delta (delta=.05)",
                batch_size=1, noise_std=0., horizon=HORIZON, replicates=REPLICATES, save_every=1,
                init_seed=INIT_SEED, data_seed=DATA_SEED, timing_seeds=TIMING_SEEDS,
                projected_limit_seconds=PROJECTED_LIMIT, wall_limit_seconds=WALL_LIMIT,
                pairing="within dimension share initial W and standard normal stream across spectra, rates, methods",
                progress="src.sgd_reliability.classify_path on feature and total risks separately",
                sampling="one independent fresh example per update, steps 1 through horizon",
                estimators=dict(joint="train W,b with the Explorer raw gradient", centered="differentiate exact trace",
                                oracle_raw="use same centered prediction, hold population trace fixed in sample gradient"))
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output/"plan.json", plan)
    meta = dict(status="running", started=datetime.now(timezone.utc).isoformat(), code=_code_version(),
                platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__, blas_threads=threads)
    _save_json(output/"metadata.json", meta)
    started = perf_counter()
    try:
        # Measure every estimator at the largest dimension on independent seeds.
        probe_cfg = SimulationConfig(**model(max(DIMS), .6, "standard"), seed=TIMING_SEEDS[0])
        probe = {}
        for method in METHODS:
            times = [run_path(probe_cfg, TIMING_SEEDS[1], method, .008, rep, 32)[1]["elapsed_seconds"]
                     for rep in (0, 1)]
            probe[method] = max(times)
        projected = sum(probe.values())*(HORIZON/32)*len(configs)*len(RATES)*REPLICATES
        meta.update(probe_seconds_per_32_steps=probe, projected_seconds=projected)
        if projected > PROJECTED_LIMIT:
            raise RuntimeError("Pilot exceeds projected runtime limit")

        n_states, n_paths = 0, 0
        with gzip.open(output/"trajectories.csv.gz", "xt", newline="") as raw_file, \
                (output/"runs.csv").open("x", newline="") as run_file:
            raw = csv.DictWriter(raw_file, fieldnames=POINT_FIELDS, lineterminator="\n")
            raw.writeheader()
            for cfg, lr, method, rep in product(configs, RATES, METHODS, range(REPLICATES)):
                if perf_counter()-started > WALL_LIMIT:
                    raise RuntimeError("Pilot reached elapsed-time limit")
                rows, summary = run_path(cfg, DATA_SEED, method, lr, rep, HORIZON)
                raw.writerows(rows)
                if n_paths == 0:
                    runs = csv.DictWriter(run_file, fieldnames=list(summary), lineterminator="\n")
                    runs.writeheader()
                runs.writerow(summary)
                n_paths += 1
                n_states += len(rows)
        meta.update(status="complete", paths=n_paths, finite_state_rows=n_states)
    except Exception as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        meta.update(elapsed_seconds=perf_counter()-started)
        _save_json(output/"metadata.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
