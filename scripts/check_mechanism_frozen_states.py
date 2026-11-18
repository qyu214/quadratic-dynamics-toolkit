"""Monte Carlo check of conditional drift at two frozen states of the path pilot."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.methods import population_risk_and_gradients
from src.optimizers import Optimizer, OptimizerConfig
from src.sgd import batch_loss_and_gradients, batch_seed_sequences, sample_batch
from src.sgd_experiments import initial_state


CHECKPOINTS = (0, 128)
N = 32768
CONTINUATION_ROOT = 64301
RATE = float(.016 * np.sqrt(2))
DELTA = .20
METRICS = ("total", "feature", "bias")


def digest(W, b):
    return sha256(W.tobytes() + np.float64(b).tobytes()).hexdigest()


def direct_risks(W, b, lam, teacher):
    # Dense reference; both selected states are safely away from zero feature risk.
    total, _, _, e = population_risk_and_gradients(W, b, lam, teacher)
    bias = .5 * e**2
    return np.array([total, total-bias, bias]), e


def select(source, name):
    table = pd.read_csv(source / name, converters={"lr": float, "delta": float})
    return table[(table.lr == RATE) & (table.delta == DELTA) & (table.replicate == 0)]


def run(source, out):
    plan = json.loads((source / "plan.json").read_text())
    model = SimulationConfig(**plan["model"], seed=plan["init_seed"])
    if (model.d, model.beta) != (32, .6) or plan["noise_std"] != 0.:
        raise ValueError("These frozen states belong to the noiseless d=32 colored pilot")
    if CONTINUATION_ROOT in (plan["init_seed"], plan["data_seed"], *plan["timing_seeds"]):
        raise ValueError("Continuation root must be fresh")
    previous = select(source, "runs.csv").iloc[0]
    paths = select(source, "trajectories.csv.gz").set_index("step")
    checks = select(source, "checkpoints.csv.gz").set_index("step")
    W, b, _ = initial_state(model, 0)
    if digest(W, b) != previous.initial_state_sha256:
        raise ValueError("Mismatched initial state")
    lam, teacher = make_diagonal_spectrum(model.d, model.beta, model.alpha, model.r)
    dense_teacher = np.diag(teacher)
    settings = OptimizerConfig(algorithm="sgd", lr=RATE, bias_lr=RATE*(1/DELTA))
    path_engine = Optimizer(settings, W.shape)
    streams = (previous.data_seed_sequence, previous.noise_seed_sequence)
    rng_x, rng_n = (np.random.default_rng(json.loads(seq)) for seq in streams)
    critical = student_t.ppf(.975, N-1)
    rows = []
    for k in range(max(CHECKPOINTS) + 1):
        if k:
            batch, y = sample_batch(rng_x, rng_n, 1, lam, teacher, 0.)
            _, grad, u = batch_loss_and_gradients(W, b, batch, y)
            b = path_engine.step(W, b, grad, u)
        start, mismatch = direct_risks(W, b, lam, dense_teacher)
        saved = paths.loc[k, ["population_risk", "feature_risk", "bias_risk",
                              "scalar_bias", "bias_mismatch"]].to_numpy(float)
        np.testing.assert_allclose([*start, b, mismatch], saved, rtol=5e-14, atol=2e-15)
        if k not in CHECKPOINTS:
            continue
        cov_seq, noise_seq = batch_seed_sequences(CONTINUATION_ROOT, model.d, model.rs, k)
        xgen, ngen = (np.random.default_rng(seq) for seq in (cov_seq, noise_seq))
        draws = np.empty((N, 3))
        for i in range(N):
            # All N calls start from the same pre-update state, with fresh independent data.
            batch, y = sample_batch(xgen, ngen, 1, lam, teacher, 0.)
            _, grad, u = batch_loss_and_gradients(W, b, batch, y)
            new_W = W.copy()
            new_b = Optimizer(settings, W.shape).step(new_W, b, grad, u)
            draws[i] = direct_risks(new_W, new_b, lam, dense_teacher)[0] - start
        if not np.isfinite(draws).all():
            raise FloatingPointError("Incomplete or nonfinite continuations")
        means = draws.mean(axis=0)
        errors = draws.std(axis=0, ddof=1)/np.sqrt(N)
        for metric, mean, se in zip(METRICS, means, errors):
            exact = float(checks.loc[k, "conditional_" + metric + "_drift"])
            rows.append(dict(step=k, replicate=0, lr=RATE, delta=DELTA, metric=metric,
                             n=N, init_seed=plan["init_seed"], path_data_seed=plan["data_seed"],
                             covariate_sequence=json.dumps(cov_seq), noise_sequence=json.dumps(noise_seq),
                             state_sha256=digest(W, b), expected_change=exact, mc_change=mean, mc_se=se,
                             mc_low=mean-critical*se, mc_high=mean+critical*se,
                             discrepancy_in_se=(mean-exact)/se))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, mode="x", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/sgd_path_mechanism"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
