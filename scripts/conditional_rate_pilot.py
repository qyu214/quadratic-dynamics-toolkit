"""Evaluate conditional one-step descent at prespecified states of the reliable-rate pilot."""
import argparse
import hashlib
import json
from math import comb, prod
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from src.conditional_descent import conditional_coefficients, descent_bounds
from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.experiments import _code_version, _save_json
from src.methods import population_risk_and_gradients
from src.optimizers import Optimizer, OptimizerConfig
from src.risk import population_risk
from src.sgd import batch_loss_and_gradients, batch_seed_sequences, sample_batch
from src.sgd_experiments import initial_state


# The old winners determine the reference paths before any new rate is selected.
CHECKPOINTS = (0, 64, 256)
REPLICATES = 8
DELTA = .05
INIT_SEED, DATA_SEED = 49101, 49102
CASES = [("isotropic16", 16, 0.), ("colored32", 32, .6),
         ("colored16_initial", 16, .6), ("isotropic32_initial", 32, 0.)]


def spectral_certificate(W, b, lam, teacher, *, delta, noise_std=0.):
    """Conservative sufficient rate from the Gaussian norm bounds in SGD_SPECTRAL_DESCENT.md."""
    m = W.shape[1]
    U = np.sqrt(lam)[:, None] * W / np.sqrt(m)
    A = U @ U.T - np.diag(lam * teacher)
    trace_M = np.sum(U**2)
    risk, grad, e, _ = population_risk_and_gradients(W, b, lam, np.diag(teacher))
    energy = np.sum(grad**2) + e**2 / delta
    if energy == 0.:
        return 0.
    # Standard normal moments, with the centered chi-square moment summed in exact integers.
    normal12 = prod(range(1, 12, 2))**(1/12)
    chi_square_centered_moment = sum(comb(12, j) * (-1)**(12-j) * prod(range(1, 2*j, 2))
                                     for j in range(13))
    q12 = chi_square_centered_moment**(1/12) * np.linalg.norm(A) + abs(e) + noise_std * normal12
    q2 = np.sqrt(2*risk + noise_std**2)
    P4 = (2/m) * q12 * normal12**2 * np.linalg.norm(lam) * np.sqrt(trace_M)
    D2 = (2 + np.sqrt(2)) * np.sqrt(trace_M) * P4 + q2/(np.sqrt(2)*delta)
    J2 = np.sqrt(1.5) * P4**2
    penalties = [D2**2 + 2*np.sqrt(risk)*J2, 2*D2*J2, J2**2]
    return min(((energy/(4*value))**(1/order) for order, value in enumerate(penalties, 1)
                if value > 0.), default=np.inf)


def snapshots(cfg, rep, rate, lam, teacher):
    W, b, _ = initial_state(cfg, rep)
    yield 0, W, b
    if rate is None:
        return
    sx, sn = batch_seed_sequences(DATA_SEED, cfg.d, cfg.rs, rep)
    rng_x, rng_noise = [np.random.default_rng(np.random.SeedSequence(seq)) for seq in (sx, sn)]
    engine = Optimizer(OptimizerConfig(algorithm="sgd", lr=rate, bias_lr=(1/DELTA)*rate), W.shape)
    for step in range(1, CHECKPOINTS[-1] + 1):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            X, y = sample_batch(rng_x, rng_noise, 1, lam, teacher, 0.)
            _, grad, u = batch_loss_and_gradients(W, b, X, y)
            b = engine.step(W, b, grad, u)
        if step in CHECKPOINTS:
            yield step, W, b


def plot(states, output):
    fig = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    labels = []
    for i, (case, d, beta) in enumerate(sorted(CASES, key=lambda entry: (entry[2], entry[1]))):
        data = states[(states.case == case) & (states.step == 0)]
        labels.append(f"d={d}\nβ={beta:g}")
        left.scatter(i + np.linspace(-.07, .07, len(data)), data.first_descent_boundary,
                     color="#237281", s=16)
        left.plot([i-.22, i+.22], [data.first_descent_boundary.median()]*2, color="#152c42", lw=2)
    left.set(xticks=range(len(labels)), xticklabels=labels, ylabel="Matrix learning rate η",
             yscale="log", title="One-step boundary at initialization")
    for case, color in (("isotropic16", "#b45b28"), ("colored32", "#326c91")):
        group = states[states.case == case]
        medians = group.groupby("step").first_descent_boundary.median()
        for _, path in group.groupby("replicate"):
            right.plot(path.step, path.first_descent_boundary, lw=.7, alpha=.38, color=color)
        legend = f"d={group.d.iloc[0]}, β={group.beta.iloc[0]:g}"
        right.plot(medians.index, medians, "o-", color=color, label=legend)
    right.set(xticks=CHECKPOINTS, xlabel="Updates along prior selected-rate path",
              yscale="log", title="Conditional boundary as the state changes")
    right.legend()
    for ax in (left, right):
        ax.grid(axis="y", alpha=.2)
    fig.savefig(output/"conditional_boundaries.png", dpi=150)


def frozen_rate_drifts(states, selections):
    """Evaluate the polynomial at the frozen rates on fixed historical-rate reference paths."""
    rows = []
    for case, decision in selections.items():
        roles = decision["roles"]
        for rate in sorted({value for value in roles.values() if value is not None}):
            for step in CHECKPOINTS:
                group = states[(states.case == case) & (states.step == step)]
                # Horner evaluation determines the drift sign even past an earlier root.
                delta_risk = rate*(group.c1 + rate*(group.c2 + rate*(group.c3 + rate*group.c4)))
                rows.append(dict(case=case, step=step, matrix_rate=rate,
                                 roles=",".join(k for k, v in roles.items() if v == rate),
                                 n_available=len(group), n_planned=REPLICATES,
                                 n_conditional_descent=int((delta_risk < 0).sum()),
                                 median_drift=delta_risk.median(), min_drift=delta_risk.min(),
                                 max_drift=delta_risk.max()))
    return pd.DataFrame(rows)


def run(empirical, prior, output):
    paths = pd.read_csv(empirical/"trajectories.csv.gz", converters={
        "lr": float, "population_risk": float, "bias_mismatch": float})
    runs = pd.read_csv(empirical/"runs.csv", converters={"lr": float})
    old = pd.read_csv(prior, converters={"best_lr": float}).set_index("case")
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output/"design.json", dict(code=_code_version(), cases=CASES, checkpoints=CHECKPOINTS,
               replicates=REPLICATES, init_seed=INIT_SEED, data_seed=DATA_SEED, delta=DELTA,
               prior_rates_csv_sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),
               empirical_input=str(empirical), at_state="before the next independent online sample"))
    records, missing = [], []
    for case, d, beta in CASES:
        cfg = SimulationConfig(d=d, r=8, rs=4, alpha=.7-beta, beta=beta, seed=INIT_SEED)
        lam, teacher = make_diagonal_spectrum(d, beta, cfg.alpha, cfg.r)
        rate = old.loc[case, "best_lr"] if case in old.index else None
        for rep in range(REPLICATES):
            if rate is not None:
                use = (paths.case == case) & (paths.split == "screen") & (paths.lr == rate) & (paths.replicate == rep)
                reference = paths[use].set_index("step")
                match = runs[(runs.case == case) & (runs.split == "screen") & (runs.lr == rate) & (runs.replicate == rep)]
                if len(match) != 1 or not reference.index.is_unique or 0 not in reference.index:
                    raise ValueError(f"Unmatched empirical reference for {case}, seed {rep}")
                last = int(reference.index.max())
            else:
                last = 0
            iterator = snapshots(cfg, rep, rate, lam, teacher)
            for k in (CHECKPOINTS if rate is not None else (0,)):
                if k > last:
                    missing.append(dict(case=case, replicate=rep, step=k, status=match.iloc[0].status))
                    continue
                step, W, b = next(iterator)
                risk, e = population_risk(W, b, lam, teacher)
                if rate is not None:
                    np.testing.assert_allclose([risk, e], reference.loc[k, ["population_risk", "bias_mismatch"]].to_numpy(float),
                                               rtol=4e-14, atol=1e-14)
                if k != step:
                    raise RuntimeError("Conditional snapshot arrived at the wrong step")
                coeff = conditional_coefficients(W, b, lam, teacher, delta=DELTA)
                boundary, sufficient = descent_bounds(coeff)
                bound = spectral_certificate(W, b, lam, teacher, delta=DELTA)
                records.append(dict(case=case, d=d, beta=beta, step=k, replicate=rep, reference_lr=rate,
                    population_risk=risk, mismatch=e, trace_sigma_squared=lam@lam,
                    c1=coeff[0], c2=coeff[1], c3=coeff[2], c4=coeff[3],
                    first_descent_boundary=boundary, coefficient_certificate=sufficient, spectral_certificate=bound))
    states = pd.DataFrame(records)
    states.to_csv(output/"states.csv", index=False)
    pd.DataFrame(missing, columns=["case","replicate","step","status"]).to_csv(output/"missing.csv", index=False)
    selections = json.loads((empirical/"frozen_screen.json").read_text())
    frozen_rate_drifts(states, selections).to_csv(output/"drift_at_frozen_rates.csv", index=False)
    plot(states, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empirical", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=Path("results/lr_pilot/tuner_results.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.empirical, args.prior, args.output)
