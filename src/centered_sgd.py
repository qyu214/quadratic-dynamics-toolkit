"""Gaussian quadratic student with exact population centering and no scalar state.

Matrix learning rates in the research driver multiply the raw sample gradient.
The oracle control uses the same predictions but holds the trace fixed during
differentiation. Both estimators use the known covariance rather than a sample
covariance estimate.
"""
import numpy as np

from .methods import loss_and_gradient
from .methods_optimized import low_rank_field
from .risk import teacher_diagonal
from .sgd import batch_loss_and_gradients


def _state(W, lam):
    W, lam = np.asarray(W, dtype=float), np.asarray(lam, dtype=float)
    if W.ndim != 2 or min(W.shape) < 1 or lam.shape != (W.shape[0],):
        raise ValueError("Expected a nonempty weight matrix and one covariance eigenvalue per row")
    if not np.isfinite(lam).all() or np.any(lam <= 0):
        raise ValueError("Covariance eigenvalues must be finite and positive")
    return W, lam


def _teacher(teacher, lam):
    diagonal = teacher_diagonal(teacher)
    if diagonal.shape != lam.shape or not np.isfinite(diagonal).all() or np.any(diagonal < 0):
        raise ValueError("Expected a finite nonnegative teacher diagonal matching the covariance")
    return diagonal


def balanced_bias(W, lam):
    """Population mean of x.T (W W.T / m) x for the given weights, m = width."""
    W, lam = _state(W, lam)
    return float(np.sum(W * (lam[:, None] * W)) / W.shape[1])


def centered_prediction(W, X, lam):
    """One centered prediction per row of X, using the known population mean."""
    W, lam = _state(W, lam)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != W.shape[0]:
        raise ValueError("Expected a batch matrix with one column per input dimension")
    projection = X @ W
    return np.sum(projection * projection, axis=1) / W.shape[1] - balanced_bias(W, lam)


def centered_batch_loss_and_gradient(W, X, y, lam, *, estimator="centered"):
    """Return the mean half-squared centered loss and a raw weight gradient.

    For q = prediction - y, centered SGD uses (2/m) q (xx.T - Sigma) W.
    The oracle_raw control uses (2/m) q xx.T W after evaluating the same
    population trace at the pre-update W. It estimates the population gradient
    without being the derivative of this individual centered sample loss.
    """
    if estimator not in ("centered", "oracle_raw"):
        raise ValueError("estimator must be 'centered' or 'oracle_raw'")
    W, lam = _state(W, lam)
    sigma_W = lam[:, None] * W
    trace = float(np.sum(W * sigma_W) / W.shape[1])
    loss, grad_W, grad_b = batch_loss_and_gradients(W, trace, X, y)
    if estimator == "centered":
        # grad_b = -mean(q), and d(trace)/dW = 2 Sigma W / m.
        grad_W += ((2.0 / W.shape[1]) * grad_b) * sigma_W
    return loss, grad_W


def centered_population_risk_gradient(W, lam, teacher):
    """Exact noise-free population risk F and its Euclidean gradient.

    This objective is the feature term in the joint model. The existing dense
    reference accumulates squared residuals directly, including near zero risk.
    Add half the observation-noise variance for the expected noisy half-loss.
    """
    W, lam = _state(W, lam)
    return loss_and_gradient(W, lam, np.diag(_teacher(teacher, lam)))


def centered_population_gf_rhs(W, lam, teacher, *, time_scale="raw"):
    """Centered weight-only GF in raw or width-preconditioned toolkit time.

    At raw time k*eta the RHS is -grad F. At toolkit time k*eta/m it is
    -m*grad F. The existing low-rank joint field has this latter weight RHS
    at zero mismatch. Re-evaluating the trace at each W removes the scalar ODE.
    """
    if time_scale not in ("raw", "toolkit"):
        raise ValueError("time_scale must be 'raw' or 'toolkit'")
    W, lam = _state(W, lam)
    diagonal = _teacher(teacher, lam)
    field, _ = low_rank_field(W, balanced_bias(W, lam), lam, lam**2 * diagonal)
    return field / W.shape[1] if time_scale == "raw" else field
