"""Experimental fresh-mini-batch SGD for the existing diagonal Gaussian model.

Half-squared sample loss, with preconditioning matching the validated GF:
W <- W - h * rs * grad_W; b <- b - h / delta * grad_b; effective time = k*h.
The GF implementation is not modified or used to approximate sample gradients.
"""
from dataclasses import asdict, dataclass
from time import perf_counter
import warnings

import numpy as np

from .dgps import sample_covariates
from .experiment_config import finite_number, positive_integer
from .risk import population_risk, teacher_diagonal


@dataclass(frozen=True)
class SGDConfig:
    learning_rate: float = 0.001
    batch_size: int = 128
    steps: int = 2000
    seed: int = 90210
    noise_std: float = 0.0
    save_every: int = 40

    def __post_init__(self):
        for key in ("batch_size", "steps", "save_every"):
            positive_integer(key, getattr(self, key))
        positive_integer("SGD seed", self.seed, minimum=0)
        for key in ("learning_rate", "noise_std"):
            object.__setattr__(self, key, finite_number(key, getattr(self, key), strict=key == "learning_rate"))
        if self.noise_std > np.sqrt(np.finfo(float).max):
            raise ValueError("noise variance must be finite")
        try:
            finite_number("steps * learning_rate", self.steps * self.learning_rate, strict=True)
        except OverflowError as exc:
            raise ValueError("steps * learning_rate must be finite") from exc

    def saved_steps(self):
        # Always include both endpoints, also when save_every does not divide steps.
        return np.unique(np.r_[np.arange(0, self.steps, self.save_every, dtype=np.int64), self.steps])

    def to_dict(self):
        return asdict(self)


class SGDStabilityError(RuntimeError):
    """Stop at the first detected nonfinite update/evaluation; never clip a run."""

    def __init__(self, step, reason):
        self.step = int(step)
        self.reason = str(reason)
        super().__init__(f"SGD failed at step {step}: {reason}. Reduce the learning rate or increase the batch size.")


def batch_loss_and_gradients(W, b, X, y):
    """Mean 1/2*(||W.T x||^2/rs - b - y)^2 and its unscaled gradients.

    No sample centering, teacher normalization change, bias re-fitting, clipping,
    momentum, or finite-data reuse. Arithmetic is O(batch_size*d*rs).
    """
    W, X, y = (np.asarray(a, dtype=float) for a in (W, X, y))
    if W.ndim != 2 or min(W.shape) < 1 or X.ndim != 2 or X.shape[1] != W.shape[0] \
            or X.shape[0] < 1 or y.shape != (X.shape[0],):
        raise ValueError("Incompatible W, batch covariates, or response shapes")
    projection = X @ W
    residual = np.sum(projection * projection, axis=1) / W.shape[1] - float(b) - y
    loss = float(0.5 * np.mean(residual * residual))
    grad_W = (2.0 / (W.shape[1] * len(X))) * (X.T @ (residual[:, None] * projection))
    return loss, grad_W, -float(np.mean(residual))


def sample_batch(rng_x, rng_noise, n, lam, diagonal, noise_std):
    """Fresh Gaussian observations with independent zero-mean Gaussian noise."""
    X = sample_covariates(rng_x, n, lam)
    y = (X * X) @ diagonal - np.dot(lam, diagonal)
    # Separate streams keep covariates unchanged when the noise scale changes.
    y += noise_std * rng_noise.standard_normal(n)
    return X, y


def batch_seed_sequences(seed, d, rs, replicate):
    """Namespace distinct from the preserved initialization SeedSequence."""
    root = [seed, d, rs, replicate, 0x534744]
    return root + [0], root + [1]


@dataclass
class SGDTrajectory:
    steps: np.ndarray
    times: np.ndarray
    risks: np.ndarray
    bias_mismatch: np.ndarray
    final_W: np.ndarray
    final_b: float
    diagnostics: dict


def solve_minibatch_sgd(W0, b0, lam, B, config, *, delta=0.05,
                        replicate=0, risk_evaluator="auto", observer=None):
    """Return exact *noise-free* population risk at selected SGD iterates.

    Only the current weights and saved scalar observations are retained. The
    separate expected noisy half-squared loss is risk + noise_std**2/2.
    An optional observer(step, risk, bias_mismatch) receives each finite saved
    observation, including the prefix before a later nonfinite failure. It is
    never given weights or an RNG; observation frequency still does not alter updates.
    """
    if not isinstance(config, SGDConfig):
        raise ValueError("config must be an SGDConfig")
    if observer is not None and not callable(observer):
        raise ValueError("observer must be callable or None")
    delta = finite_number("delta", delta, strict=True)
    positive_integer("replicate", replicate, minimum=0)
    W = np.array(W0, dtype=float, copy=True)
    lam, diagonal = np.asarray(lam, dtype=float), teacher_diagonal(B)
    if W.ndim != 2 or min(W.shape) < 1 or lam.shape != (W.shape[0],) or diagonal.shape != lam.shape \
            or not np.isfinite(W).all() or not np.isfinite(lam).all() or not np.isfinite(diagonal).all() \
            or np.any(lam <= 0) or np.any(diagonal < 0) or not np.isfinite(b0):
        raise ValueError("Invalid initial state or diagonal Gaussian model")
    if risk_evaluator not in ("auto", "blocked", "dense"):
        raise ValueError("Invalid risk evaluator")
    b, h, rs = float(b0), config.learning_rate, W.shape[1]
    if h >= 2 * delta:
        warnings.warn("learning_rate >= 2*delta violates the fixed-W mean bias Euler stability bound; "
                      "coupled stochastic dynamics can destabilize even earlier", RuntimeWarning, stacklevel=2)
    sx, sn = batch_seed_sequences(config.seed, len(lam), rs, replicate)
    rng_x, rng_noise = (np.random.default_rng(np.random.SeedSequence(s)) for s in (sx, sn))
    saved = config.saved_steps()
    risks, mismatch = np.empty(len(saved)), np.empty(len(saved))
    stats = dict(algorithm="SGD", updates=config.steps, sample_count=config.steps * config.batch_size,
                 saved_points=len(saved), data_seed_sequence=sx, noise_seed_sequence=sn,
                 risk_evaluator=risk_evaluator, risk_seconds=0.)
    tick = perf_counter()

    def observe(index, step):
        start = perf_counter()
        risk, e = population_risk(W, b, lam, diagonal, evaluator=risk_evaluator, diagnostics=stats)
        stats["risk_seconds"] += perf_counter() - start
        if not np.isfinite(risk) or not np.isfinite(e):
            raise SGDStabilityError(step, "nonfinite exact population risk or bias mismatch")
        risks[index], mismatch[index] = risk, e
        if observer is not None:
            observer(int(step), float(risk), float(e))

    step = 0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            observe(0, 0)
            next_saved = 1
            for step in range(1, config.steps + 1):
                X, y = sample_batch(rng_x, rng_noise, config.batch_size, lam, diagonal, config.noise_std)
                _, grad_W, grad_b = batch_loss_and_gradients(W, b, X, y)
                # Both gradients use the same pre-update W,b and mini-batch.
                W -= (h * rs) * grad_W
                b -= (h / delta) * grad_b
                if not np.isfinite(W).all() or not np.isfinite(b):
                    raise SGDStabilityError(step, "nonfinite weights or bias")
                if step == saved[next_saved]:
                    observe(next_saved, step)
                    next_saved += 1
    except (FloatingPointError, OverflowError) as exc:
        raise SGDStabilityError(step, str(exc)) from exc
    stats["runtime_seconds"] = perf_counter() - tick
    return SGDTrajectory(saved, saved * h, risks, mismatch, W, b, stats)
