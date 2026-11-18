"""Independent finite-dimensional quadrature and Monte Carlo checks of centered SGD."""
import argparse
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.centered_drift import centered_coefficients
from src.centered_sgd import centered_batch_loss_and_gradient
from src.conditional_descent import descent_bounds
from src.methods import loss_and_gradient
from src.optimizers import Optimizer, OptimizerConfig


W_CHECK = np.array([[.6, -.2, .15], [.4, .8, -.3]])
LAM_CHECK = np.array([1., .38])
TEACHER_CHECK = np.array([1., 0.])
NAMES = ["minus_G", "C2", "C3", "C4"]


def gaussian_grid(orders):
    """Nodes for standard normal coordinates, allowing a different degree for noise."""
    rules = [np.polynomial.hermite_e.hermegauss(n) for n in orders]
    for indices in product(*(range(n) for n in orders)):
        node = np.array([rule[0][i] for rule, i in zip(rules, indices)])
        mass = np.prod([rule[1][i] / np.sqrt(2*np.pi) for rule, i in zip(rules, indices)])
        yield node, mass


def sample_coefficients(W, lam, teacher, grads):
    """Expand the squared residual for each supplied sample gradient, without moments."""
    root = np.sqrt(lam[:, None] / W.shape[1])
    U = root * W
    V = root * grads
    A = U @ U.T - np.diag(lam * teacher)
    uv = U @ V.swapaxes(-1, -2)
    L = uv + uv.swapaxes(-1, -2)
    K = V @ V.swapaxes(-1, -2)
    def inner(X, Y):
        return np.sum(X * Y, axis=(-1, -2))
    return np.stack((-2*inner(A, L), inner(L, L) + 2*inner(A, K),
                     -2*inner(L, K), inner(K, K)), axis=-1)


def quadrature_check(W, lam, teacher, noise_std, rates):
    """Use the existing one-example gradient, matrix update, and dense feature objective."""
    coeff = np.zeros(4)
    drifts = np.zeros(len(rates))
    dense_teacher = np.diag(teacher)
    F, _ = loss_and_gradient(W, lam, dense_teacher)
    optimizers = [Optimizer(OptimizerConfig(algorithm="sgd", lr=float(rate)), W.shape) for rate in rates]
    for node, mass in gaussian_grid([9]*len(lam) + ([3] if noise_std else [])):
        X = (np.sqrt(lam) * node[:len(lam)])[None, :]
        y = (X**2 - lam) @ teacher
        if noise_std:
            y += noise_std * node[-1]
        _, g = centered_batch_loss_and_gradient(W, X, y, lam, estimator="centered")
        coeff += mass * sample_coefficients(W, lam, teacher, g)
        for j, optimizer in enumerate(optimizers):
            updated = W.copy()
            optimizer.step_matrix(updated, g)
            F_after, _ = loss_and_gradient(updated, lam, dense_teacher)
            drifts[j] += mass * (F_after - F)
    return coeff, drifts


def vectorized_observations(z, rates):
    """Independent direct updates for many Gaussian examples at the same state."""
    W, lam, teacher = W_CHECK, LAM_CHECK, TEACHER_CHECK
    X = np.sqrt(lam) * z
    projection = X @ W
    m = W.shape[1]
    y = (X**2 - lam) @ teacher
    residual = (np.sum(projection**2, axis=1) - np.sum(lam[:, None] * W**2)) / m - y
    grads = (2.0/m) * residual[:, None, None] * (X[:, :, None]*projection[:, None, :] - lam[:, None]*W)
    coeff = sample_coefficients(W, lam, teacher, grads)
    F = loss_and_gradient(W, lam, np.diag(teacher))[0]
    direct = []
    for rate in rates:
        updated = W - rate * grads
        error = updated @ updated.swapaxes(1, 2) / m - np.diag(teacher)
        direct.append(np.sum(error**2 * lam[:, None] * lam, axis=(1, 2)) - F)
    return np.column_stack((coeff, *direct))


def run(output, seed=71712, blocks=32, block_size=4096):
    if blocks < 2 or block_size < 1:
        raise ValueError("Each sampling method needs at least two independent nonempty blocks")
    W, lam, teacher = W_CHECK, LAM_CHECK, TEACHER_CHECK
    exact = centered_coefficients(W, lam, teacher)
    boundary = descent_bounds(exact)[0]
    rates = np.array([.5, 1.25]) * boundary
    target = np.r_[exact, (rates[:, None] ** np.arange(1, 5)) @ exact]
    metrics = NAMES + ["drift_half_boundary", "drift_1.25_boundary"]
    quad_c, quad_d = quadrature_check(W, lam, teacher, 0., rates)

    # A 17-point rule per input coordinate also integrates the squared degree-16
    # observables. This gives the true MC variance under the original proposal.
    nodes, mass = zip(*gaussian_grid([17]*len(lam)))
    delta = vectorized_observations(np.asarray(nodes), rates) - target
    exact_se = np.sqrt(np.asarray(mass) @ (delta**2) / (blocks * block_size))

    samples, estimates = [], []
    for method_index, method in enumerate(("plain_gaussian", "gaussian_mixture_IS")):
        groups = []
        for block in range(blocks):
            rng = np.random.default_rng(np.random.SeedSequence([seed, method_index, block]))
            z = rng.standard_normal((block_size, len(lam)))
            weights = np.ones(block_size)
            if method == "gaussian_mixture_IS":
                # q = (N(0,I) + N(0,4I))/2; p/q is bounded by 2.
                z[rng.random(block_size) < .5] *= 2
                norm2 = np.sum(z*z, axis=1)
                weights = 2 / (1 + np.exp((3/8)*norm2) / 2**len(lam))
            average = np.mean(vectorized_observations(z, rates)*weights[:, None], axis=0)
            groups.append(average)
            samples.append(dict(method=method, block=block, **dict(zip(metrics, average))))
        means = np.mean(groups, axis=0)
        se = np.std(groups, axis=0, ddof=1) / np.sqrt(blocks)
        half = student_t.ppf(.975, blocks-1) * se
        for j, metric in enumerate(metrics):
            estimates.append(dict(method=method, quantity=metric, exact=target[j],
                                  mean=means[j], block_se=se[j], low=means[j]-half[j], high=means[j]+half[j],
                                  exact_iid_se=exact_se[j] if method == "plain_gaussian" else None))
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(samples).to_csv(output / "mc_blocks.csv", index=False)
    pd.DataFrame(estimates).to_csv(output / "mc_summary.csv", index=False)
    metadata = dict(W=W.tolist(), lam=lam.tolist(), teacher=teacher.tolist(), noise_std=0.,
                    boundary=boundary, lr=rates.tolist(), seed=seed, blocks=blocks, block_size=block_size,
                    rng="numpy.default_rng(SeedSequence([seed, method_index, block])) with PCG64",
                    numpy=np.__version__, python=platform.python_version(),
                    exact_coefficients=exact.tolist(), quadrature_coefficients=quad_c.tolist(),
                    quadrature_actual_drifts=quad_d.tolist(), predicted_drifts=target[4:].tolist())
    (output / "validation.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=71712)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=4096)
    args = parser.parse_args()
    run(args.output, args.seed, args.blocks, args.block_size)
