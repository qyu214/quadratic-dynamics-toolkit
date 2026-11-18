"""Paired online SGD paths with exact conditional drift at prespecified states."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest

from scripts.conditional_rate_pilot import spectral_certificate
from scripts.lr_pilot import THREAD_VARS, model
from src.conditional_descent import conditional_coefficients, descent_bounds
from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.experiments import _code_version, _save_json
from src.optimizer_experiments import _statistics
from src.optimizers import Optimizer, OptimizerConfig
from src.risk import population_risk
from src.sgd import batch_loss_and_gradients, batch_seed_sequences, sample_batch
from src.sgd_component_drift import component_coefficients
from src.sgd_experiments import initial_state
from src.sgd_reliability import classify_path, summarize_rate


RATES = (.011313708498984757, .016, float(.016 * np.sqrt(2)), .032)
DELTAS = (.05, .20)
HORIZON = 256
REPLICATES = 16
CHECKPOINTS = (0, 1, 8, 32, 64, 128, 192, 255, 256)
FULL_DRIFT_RATE = RATES[2]
FULL_DRIFT_REPS = 8
INIT_SEED, DATA_SEED = 64101, 64102
TIMING_SEEDS = (64103, 64104)
PROJECTED_LIMIT, WALL_LIMIT = 120., 180.
COMPONENTS = {"total": "population_risk", "feature": "feature_risk", "bias": "bias_risk"}


def state_metrics(W, b, lam, teacher, delta, risk, e):
    """Compute feature error directly in whitened coordinates and gradient energy in W,b units."""
    m = W.shape[1]
    sqrt_lam = np.sqrt(lam)
    U = sqrt_lam[:, None] * W / np.sqrt(m)
    A = U @ U.T - np.diag(lam * teacher)
    feature = np.sum(A*A)
    grad = (2 / np.sqrt(m)) * sqrt_lam[:, None] * (2 * (A @ U) - e*U)
    weight_energy = np.sum(grad*grad)
    bias_energy = e*e/delta
    return dict(population_risk=risk, feature_risk=feature, bias_risk=.5*e*e,
                scalar_bias=b, bias_mismatch=e, trace_M=np.sum(U*U),
                weight_gradient_energy=weight_energy, bias_gradient_energy=bias_energy,
                gradient_energy=weight_energy+bias_energy)


def polynomial_change(coefficients, lr):
    return float(lr * np.polynomial.polynomial.polyval(lr, coefficients))


def forecast(W, b, lam, teacher, delta, lr, *, checkpoint):
    """Integrate the next training example at the current state, before drawing it."""
    total = conditional_coefficients(W, b, lam, teacher, delta=delta)
    feature, bias = component_coefficients(W, b, lam, teacher, delta=delta, total=total)
    values = dict(conditional_total_drift=polynomial_change(total, lr),
                  conditional_feature_drift=polynomial_change(feature, lr),
                  conditional_bias_drift=polynomial_change(bias, lr))
    if checkpoint:
        boundary, sufficient = descent_bounds(total)
        alternate = DELTAS[1] if delta == DELTAS[0] else DELTAS[0]
        other_coeff = conditional_coefficients(W, b, lam, teacher, delta=alternate)
        # At a fixed pre-update state the weight step is identical for either scalar rate.
        alternate_total = polynomial_change(other_coeff, lr)
        values.update(first_descent_boundary=boundary, coefficient_certificate=sufficient,
                      spectral_certificate=spectral_certificate(W, b, lam, teacher, delta=delta),
                      alternate_delta=alternate, alternate_total_drift=alternate_total,
                      alternate_bias_drift=alternate_total-values["conditional_feature_drift"])
        for name, coefficients in (("total", total), ("feature", feature), ("bias", bias)):
            values.update({f"{name}_c{i}": x for i, x in enumerate(coefficients, 1)})
    return values


def observe_path(cfg, data_seed, lr, delta, rep, horizon, checkpoints, full_drift):
    """Return all finite states, planned predictor rows, and a classified run."""
    started = perf_counter()
    lam, teacher = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    W, b, init_sequence = initial_state(cfg, rep)
    initial_hash = sha256(W.tobytes() + np.float64(b).tobytes()).hexdigest()
    sx, sn = batch_seed_sequences(data_seed, cfg.d, cfg.rs, rep)
    rng_x, rng_noise = [np.random.default_rng(np.random.SeedSequence(seq)) for seq in (sx, sn)]
    optimizer = Optimizer(OptimizerConfig(algorithm="sgd", lr=lr, bias_lr=lr*(1/delta)), W.shape)
    key = dict(lr=lr, delta=delta, replicate=rep)
    steps, forecasts = [], {}
    status, error = "bounded_finite", ""
    for k in range(horizon + 1):
        # Only failures in the validated SGD update or population risk terminate the trajectory.
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if k:
                    X, y = sample_batch(rng_x, rng_noise, 1, lam, teacher, 0.)
                    loss, grad, u = batch_loss_and_gradients(W, b, X, y)
                    if not np.isfinite(loss):
                        raise FloatingPointError("nonfinite mini-batch loss")
                    b = optimizer.step(W, b, grad, u)
                risk, e = population_risk(W, b, lam, teacher, evaluator=cfg.risk_evaluator)
                if not np.isfinite([risk, e]).all():
                    raise FloatingPointError("nonfinite risk or bias mismatch")
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            status = "numerical_failure" if isinstance(exc, np.linalg.LinAlgError) else "nonfinite"
            error = str(exc)
            break
        state = dict(**key, step=k, population_risk=risk, bias_mismatch=e, scalar_bias=b)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                state.update(state_metrics(W, b, lam, teacher, delta, risk, e))
            state["metrics_status"] = "ok"
        except (FloatingPointError, OverflowError) as exc:
            state["metrics_status"] = str(exc)
        steps.append(state)
        if risk/max(1., steps[0]["population_risk"]) > 10:
            status = "exploding_finite"
        if k in checkpoints or (full_drift and k < horizon):
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    values = forecast(W, b, lam, teacher, delta, lr, checkpoint=k in checkpoints)
                forecasts[k] = dict(**state, **values, drift_status="ok")
            except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
                forecasts[k] = dict(**state, drift_status="unrepresentable", diagnostic_error=str(exc))

    planned = sorted(set(checkpoints).union(range(horizon) if full_drift else ()))
    checkpoint_rows, full_rows = [], []
    for k in planned:
        row = forecasts.get(k, dict(**key, step=k, drift_status="state_unavailable"))
        row.update(state_available=k < len(steps), next_planned=k < horizon,
                   next_available=k+1 < len(steps))
        for term, metric in COMPONENTS.items():
            if k+1 < len(steps) and metric in steps[k+1] and metric in steps[k]:
                row[f"realized_{term}_drift"] = steps[k+1][metric] - steps[k][metric]
        if k in checkpoints:
            checkpoint_rows.append(row)
        if full_drift and k < horizon:
            full_rows.append(row)

    classification = classify_path([r["step"] for r in steps], [r["population_risk"] for r in steps],
                                   status, horizon)
    run = dict(**key, **classification, initial_state_sha256=initial_hash, error=error,
               initial_seed_sequence=json.dumps(init_sequence), data_seed_sequence=json.dumps(sx),
               noise_seed_sequence=json.dumps(sn), elapsed_seconds=perf_counter()-started)
    for metric in ("feature_risk", "bias_risk"):
        if classification["complete"] and all(metric in row for row in steps):
            run["terminal_"+metric] = steps[-1][metric]
            run["average_"+metric] = float(np.mean([r[metric] for r in steps[1:]]))
    return steps, checkpoint_rows, full_rows, run


def paired_bias_effects(runs):
    """Independent observations are matched replicate pairs within a fixed matrix rate."""
    rows = []
    for lr, group in runs.groupby("lr"):
        fast, slow = [group[group.delta == delta].set_index("replicate").sort_index() for delta in DELTAS]
        if not fast.index.is_unique or not slow.index.equals(fast.index):
            raise ValueError("Missing or duplicated replicate in bias comparison")
        for identity in ("initial_state_sha256", "data_seed_sequence", "noise_seed_sequence"):
            if not fast[identity].equals(slow[identity]):
                raise ValueError(f"Pairing mismatch in {identity}")
        n = len(fast)
        for metric in ("success", "finite_excursion", "nonfinite", "terminal_risk", "terminal_feature_risk",
                       "terminal_bias_risk", "average_feature_risk", "average_bias_risk"):
            difference = (slow[metric].astype(float) - fast[metric].astype(float)).dropna()
            mean, low, high, _ = _statistics(difference, n)
            info = {}
            if metric in ("success", "finite_excursion", "nonfinite"):
                plus, minus = int((difference > 0).sum()), int((difference < 0).sum())
                ci_plus, ci_minus = [binomtest(count, n).proportion_ci(.975) for count in (plus, minus)]
                low, high = ci_plus.low-ci_minus.high, ci_plus.high-ci_minus.low
                info.update(slow_only=plus, fast_only=minus)
            rows.append(dict(lr=lr, metric=metric, n_paired=len(difference), n_planned=n,
                             slow_minus_fast=mean, low=low, high=high, **info))
    return pd.DataFrame(rows)


def drift_agreement(checkpoints):
    """Compare the conditional mean increment and one realized increment at the same state."""
    rows = []
    for (lr, delta), group in checkpoints[checkpoints.next_planned].groupby(["lr", "delta"]):
        n = group.replicate.nunique()
        number_checkpoints = group.step.nunique()
        for term in COMPONENTS:
            columns = [f"conditional_{term}_drift", f"realized_{term}_drift"]
            pairs = group.set_index(["replicate", "step"])[columns].dropna()
            blocks = [(str(k), pairs[pairs.index.get_level_values("step") == k])
                      for k in sorted(group.step.unique())]
            complete = pairs.groupby(level="replicate").filter(lambda g: len(g) == number_checkpoints)
            blocks.append(("path_average", complete.groupby(level="replicate").mean()))
            for label, paired in blocks:
                residual = paired.iloc[:, 1] - paired.iloc[:, 0]
                means = [_statistics(values, n)[0] for _, values in paired.items()]
                center, low, high, _ = _statistics(residual, n)
                rows.append(dict(lr=lr, delta=delta, step=label, component=term,
                                 n_pairs=len(paired), n_planned=n, mean_conditional=means[0],
                                 mean_realized=means[1], mean_residual=center, residual_low=low,
                                 residual_high=high))
    return pd.DataFrame(rows)


def run(output):
    if any(os.getenv(name) != "1" for name in THREAD_VARS):
        raise ValueError("Set BLAS/OpenMP thread counts to one before running the pilot")
    cfg = SimulationConfig(**model(32, .6, "standard"), seed=INIT_SEED, replicates=REPLICATES)
    plan = dict(model=model(32, .6, "standard"), replicates=REPLICATES, horizon=HORIZON,
                matrix_rates=RATES, deltas=DELTAS, bias_rate="matrix_rate / delta", batch=1, noise_std=0.,
                init_seed=INIT_SEED, data_seed=DATA_SEED, timing_seeds=TIMING_SEEDS,
                checkpoints=CHECKPOINTS, full_drift_rate=FULL_DRIFT_RATE,
                full_drift_replicates=list(range(FULL_DRIFT_REPS)), projected_limit=PROJECTED_LIMIT,
                wall_limit=WALL_LIMIT, terminal="prediction at N has no observed successor",
                time_average="mean over post-update steps 1..N",
                uncertainty="Pointwise approximate 95% paired t intervals on complete cohorts; paired binary "
                            "differences bound the two discordance proportions at 97.5% each.",
                reliability="unchanged N=256 joint success criterion in src.sgd_reliability")
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output/"plan.json", plan)
    meta = dict(status="running", started=datetime.now(timezone.utc).isoformat(), code=_code_version(),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, platform=platform.platform(),
                blas_threads={k: os.getenv(k) for k in THREAD_VARS})
    _save_json(output/"metadata.json", meta)
    started = perf_counter()
    try:
        timing_cfg = SimulationConfig(**model(32, .6, "standard"), seed=TIMING_SEEDS[0])
        # A conservative projection treats every short block as having two expensive checkpoint roots.
        probe_seconds = []
        for full in (False, True):
            elapsed = []
            for rep in (0, 1):
                tick = perf_counter()
                observe_path(timing_cfg, TIMING_SEEDS[1], .016, .05, rep, 32, (0, 16, 32), full)
                elapsed.append(perf_counter()-tick)
            probe_seconds.append(max(elapsed))
        cells = len(RATES)*len(DELTAS)*REPLICATES
        dense = len(DELTAS)*FULL_DRIFT_REPS
        projected = HORIZON/32*((cells-dense)*probe_seconds[0] + dense*probe_seconds[1])
        meta.update(timing_seconds_per_32_steps=probe_seconds, projected_seconds=projected)
        if projected > PROJECTED_LIMIT:
            raise RuntimeError("Mechanism pilot exceeds projected budget")
        all_steps, all_checkpoints, all_full, all_runs = [], [], [], []
        for rate in RATES:
            for delta in DELTAS:
                for rep in range(REPLICATES):
                    if perf_counter()-started > WALL_LIMIT:
                        raise RuntimeError("Mechanism pilot reached its elapsed-time cap")
                    step, checks, full, summary = observe_path(
                        cfg, DATA_SEED, rate, delta, rep, HORIZON, CHECKPOINTS,
                        rate == FULL_DRIFT_RATE and rep < FULL_DRIFT_REPS)
                    all_steps.extend(step)
                    all_checkpoints.extend(checks)
                    all_full.extend(full)
                    all_runs.append(summary)
        steps, checks, full, runs = (pd.DataFrame(x) for x in (all_steps, all_checkpoints, all_full, all_runs))
        for name, table in (("trajectories.csv.gz", steps), ("checkpoints.csv.gz", checks),
                            ("drift_steps.csv.gz", full), ("runs.csv", runs)):
            table.to_csv(output/name, index=False)
        rates = [dict(lr=rate, delta=delta, **summarize_rate(group))
                 for (rate, delta), group in runs.groupby(["lr", "delta"])]
        pd.DataFrame(rates).to_csv(output/"rates.csv", index=False)
        paired_bias_effects(runs).to_csv(output/"paired_bias.csv", index=False)
        drift_agreement(checks).to_csv(output/"drift_agreement.csv", index=False)
        meta.update(status="complete", elapsed_seconds=perf_counter()-started, paths=len(runs),
                    state_rows=len(steps), checkpoint_rows=len(checks), full_drift_rows=len(full))
    except Exception as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        _save_json(output/"metadata.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
