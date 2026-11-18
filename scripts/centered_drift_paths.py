"""Paired finite-horizon mechanism study for exact-centered, online Gaussian SGD."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.centered_drift import centered_coefficients
from src.centered_padding import controlled_model
from src.centered_sgd import centered_batch_loss_and_gradient
from src.conditional_descent import descent_bounds
from src.dgps import initialize_student, sample_covariates
from src.experiments import _code_version, _save_json
from src.optimizer_gf import solve_reference
from src.optimizers import Optimizer, OptimizerConfig
from src.risk import population_risk
from src.sgd_reliability import classify_path


def study_design(size):
    smoke = size == "smoke"
    return dict(design=size, spectra=["head", "spread", "spike"],
                initializations=["head_supported", "standard_gaussian"], raw_rates=[.01, .04],
                replicates=2 if smoke else 12, seed=73001 if smoke else 73002,
                budget=8 if smoke else 32, gf_time=.08 if smoke else .32,
                extra_checkpoints=[0, 1, 4] if smoke else [0, 1, 8],
                gf_rtol=1e-12, gf_atol=1e-14, noise_std=0., batch_size=1)


def coupled_inputs(W, lam, teacher, initialization, seed, rep, steps):
    """Same standard-normal head, tail, and standardized weight rows for paired arms."""
    def rng(stream):
        return np.random.default_rng(np.random.SeedSequence([seed, rep, stream]))

    head = len(controlled_model("head")[1])
    # Generate all three potential tail coordinates even for the unpadded arm.
    z = np.column_stack((sample_covariates(rng(1), steps, np.ones(head)),
                         sample_covariates(rng(2), steps, np.ones(3))))
    X = z[:, :len(lam)] * np.sqrt(lam)
    y = (X[:, :head]**2) @ teacher[:head] - lam[:head] @ teacher[:head]
    if initialization == "standard_gaussian":
        W = initialize_student(rng(0), *W.shape, std="paper")
    elif initialization != "head_supported":
        raise ValueError("Unknown initialization regime")
    return W, X, y


def risk_parts(W, lam, teacher, head):
    risk = population_risk(W, None, lam, teacher, evaluator="blocked")[0]
    U = np.sqrt(lam[:, None] / W.shape[1]) * W
    H, J = U[:head], U[head:]
    head_residual = H @ H.T - np.diag(lam[:head] * teacher[:head])
    return dict(feature_risk=risk, head_risk=np.sum(head_residual**2),
                tail_weighted_trace=np.sum(J**2),
                tail_risk=2*np.sum((J @ H.T)**2) + np.sum((J @ J.T)**2))


def observe_drift(W, lam, teacher, eta):
    try:
        with np.errstate(over="raise", invalid="raise"):
            coefficients = centered_coefficients(W, lam, teacher)
            boundary, _ = descent_bounds(coefficients)
            drift = eta * np.polynomial.polynomial.polyval(eta, coefficients)
        return dict(gradient_energy=-coefficients[0], C2=coefficients[1], C3=coefficients[2],
                    C4=coefficients[3], descent_boundary=boundary, expected_change=drift,
                    diagnostic_error="")
    except (FloatingPointError, OverflowError) as exc:
        return dict(diagnostic_error=str(exc))


def run_path(W0, lam, teacher, X, y, eta, gf, times, horizon, checkpoints, head):
    W = W0.copy()
    engine = Optimizer(OptimizerConfig(algorithm="sgd", lr=eta), W.shape)
    states, drifts = [], []
    failure = ""
    for step in range(horizon + 1):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if step:
                    loss, g = centered_batch_loss_and_gradient(W, X[step-1:step], y[step-1:step], lam)
                    if not np.isfinite(loss):
                        raise FloatingPointError("Nonfinite centered sample loss")
                    engine.step_matrix(W, g)
                parts = risk_parts(W, lam, teacher, head)
                if not np.all(np.isfinite(list(parts.values()))):
                    raise FloatingPointError("Nonfinite feature-risk observation")
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            failure = str(exc)
            break
        point = dict(step=step, gf_time=times[step], gf_risk=gf[step], **parts)
        states.append(point)
        if step in checkpoints:
            drifts.append(dict(**point, **observe_drift(W, lam, teacher, eta)))
    for d in drifts:
        next_step = d["step"] + 1
        d["realized_change"] = (states[next_step]["feature_risk"] - d["feature_risk"]
                                if next_step < len(states) else np.nan)
    return states, drifts, failure


def run_study(design, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    _save_json(output/"design.json", design)
    models = {name: controlled_model(name) for name in design["spectra"]}
    _save_json(output/"models.json", {name: dict(W_head_supported=W.tolist(), covariance=s.tolist(),
               teacher=h.tolist()) for name, (W,s,h) in models.items()})
    head = len(controlled_model("head")[1])
    paths, diagnostics, endpoints = [], [], []
    for spectrum, (fixed, lam, teacher) in models.items():
        width = fixed.shape[1]
        common_time_steps = {rate: round(design["gf_time"] * width / rate) for rate in design["raw_rates"]}
        grids = {eta: np.arange(max(n, design["budget"]) + 1) * (eta / width)
                 for eta, n in common_time_steps.items()}
        if any(not np.isclose(n * eta / width, design["gf_time"], atol=1e-14, rtol=0.)
               for eta, n in common_time_steps.items()):
            raise ValueError("Fixed GF time must fall on each optimizer grid")
        union = np.unique(np.concatenate(list(grids.values())))
        for init in design["initializations"]:
            for rep in range(design["replicates"]):
                W, X, y = coupled_inputs(fixed, lam, teacher, init, design["seed"], rep,
                                         max(map(len, grids.values())) - 1)
                gf = solve_reference(W, None, lam, teacher, union, bias_speed=None, evaluator="blocked",
                                     rtol=design["gf_rtol"], atol=design["gf_atol"])["feature_risk"]
                for eta, times in grids.items():
                    horizons = dict(fixed_samples=design["budget"], fixed_gf_time=common_time_steps[eta])
                    checkpoints = {*design["extra_checkpoints"], *horizons.values()}
                    curve = gf[np.searchsorted(union, times)]
                    ident = dict(initialization=init, spectrum=spectrum, eta=eta, replicate=rep)
                    states, drift, error = run_path(W, lam, teacher, X, y, eta, curve, times, len(times)-1,
                                                    checkpoints, head)
                    paths.extend({**ident, **p} for p in states)
                    diagnostics.extend({**ident, **d} for d in drift)
                    for protocol, n in horizons.items():
                        risks = [s["feature_risk"] for s in states[:n+1]]
                        status = "bounded_finite" if len(risks) == n+1 else "nonfinite"
                        if status == "bounded_finite" and max(risks) / max(1., risks[0]) > 10:
                            status = "exploding_finite"
                        scored = classify_path(range(len(risks)), risks, status, n)
                        endpoints.append(dict(**ident, protocol=protocol, gf_time=times[n], gf_risk=curve[n],
                            tracking_error=risks[-1]-curve[n] if scored["complete"] else np.nan, **scored,
                            error=error if not scored["complete"] else "", W0_sha256=sha256(W.tobytes()).hexdigest()))
    tables = dict(paths=pd.DataFrame(paths), checkpoints=pd.DataFrame(diagnostics), endpoints=pd.DataFrame(endpoints))
    cohort_keys = ["initialization", "spectrum", "eta", "protocol"]
    summaries = []
    for key, group in tables["endpoints"].groupby(cohort_keys, sort=False):
        n, successes = len(group), int(group.success.sum())
        ci = binomtest(successes, n).proportion_ci(method="exact")
        summaries.append(dict(**dict(zip(cohort_keys, key)), n=n, n_completed=int(group.complete.sum()),
            n_nonfinite=int(group.nonfinite.sum()), n_finite_excursion=int(group.finite_excursion.sum()),
            n_net_progress=int(group.net_progress.sum()), n_sustained_down=int(group.sustained_down.sum()),
            successes=successes, success_fraction=successes/n, success_low=ci.low, success_high=ci.high,
            median_abs_tracking_error=group.tracking_error.abs().median() if group.complete.all() else np.nan,
            median_risk=group.terminal_risk.median() if group.complete.all() else np.nan))
    tables["summary"] = pd.DataFrame(summaries)
    # Matched net effect = injected tail-block risk + change in head-block risk.
    keys = ["initialization", "eta", "replicate", "step"]
    head_rows = tables["paths"].query("spectrum == 'head'")[keys+["feature_risk"]]
    paired = tables["paths"].query("spectrum != 'head'").merge(head_rows, on=keys, validate="many_to_one",
                                                               suffixes=("", "_unpad"))
    paired["padded_minus_head"] = paired.feature_risk - paired.feature_risk_unpad
    paired["head_block_difference"] = paired.head_risk - paired.feature_risk_unpad
    tables["padding_pairs"] = paired[keys+["spectrum","padded_minus_head","head_block_difference","tail_risk"]]
    for name, table in tables.items():
        table.to_csv(output/(name+".csv"), index=False)
    metadata = dict(code=_code_version(), numpy=np.__version__, scipy=version("scipy"), pandas=pd.__version__,
                    threads={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                             "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}, runtime_seconds=perf_counter()-started,
                    paths=len(endpoints)//2, observations=len(paths), checkpoints=len(diagnostics),
                    diagnostic_failures=sum(bool(p.get("diagnostic_error")) for p in diagnostics))
    _save_json(output/"metadata.json", metadata)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=["smoke", "pilot"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_study(study_design(args.design), args.output)
