"""Conditional feature and centering drift of one online Gaussian SGD update."""
import numpy as np

from .conditional_descent import _QuadraticMoments, conditional_coefficients
from .risk import teacher_diagonal


def component_coefficients(W, b, lam, teacher, *, delta=.05, noise_std=0., total=None):
    """Return two float64 quartics (eta through eta^4) for F and B=e^2/2.

    An optional total is the output of conditional_coefficients at the same state
    and timescale. The highest-order term splits in an exact 2:1 ratio. Evaluate
    lower orders for each component directly to avoid subtracting a large bias
    term from total drift when the feature contribution is small.
    """
    W, lam = np.asarray(W, dtype=float), np.asarray(lam, dtype=float)
    diagonal = teacher_diagonal(teacher)
    if total is None:
        total = conditional_coefficients(W, b, lam, diagonal, delta=delta, noise_std=noise_std)
    total = np.asarray(total, dtype=float)
    if (total.shape != (4,) or not np.isfinite(total).all() or W.ndim != 2 or min(W.shape) < 1
            or lam.shape != (W.shape[0],) or diagonal.shape != lam.shape or not np.isfinite(W).all()
            or not np.isfinite(lam).all() or np.any(lam <= 0) or not np.isfinite(diagonal).all()
            or not np.isfinite([b, delta, noise_std]).all() or delta <= 0 or noise_std < 0):
        raise ValueError("Expected valid online state, bias timescale, noise and four total coefficients")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        h = 2/W.shape[1]
        root = np.sqrt(lam)[:, None]
        weights = root * W
        M = (weights @ weights.T) / W.shape[1]
        A = M - np.diag(lam * diagonal)
        e = b - np.trace(M)
        sigma_M = lam[:, None] * M
        forms = dict(q=A, p=M, a=np.diag(lam**2), l=(sigma_M + sigma_M.T)/2,
                     j=M @ M, w=lam[:, None]*A*lam)
        moment = _QuadraticMoments(forms, -e, noise_std**2)

        grad_feature = (2*h) * root * (A @ weights)
        grad_total = grad_feature - (h*e) * root * weights
        mix = h**3 * moment(3, "pal")
        common_fourth = total[3]/1.5  # K is rank one, so ||K||_F^2 = (tr K)^2.
        feature = np.array([
            -np.sum(grad_feature * grad_total),
            2*h**2 * (moment(2, "aj") + moment(2, "ll") + moment(2, "pw")),
            -4*mix,
            common_fourth,
        ])
        bias = np.array([
            e * (-e/delta + 2*h*moment(1, "l")),
            moment(2)/(2*delta**2) + (2*h/delta)*moment(2, "l")
            + 2*h**2*moment(2, "ll") - e*h**2*moment(2, "pa"),
            -2*mix - (h**2/delta)*moment(3, "pa"),
            common_fourth/2,
        ])
    if not np.isfinite(feature).all() or not np.isfinite(bias).all():
        raise FloatingPointError("Unrepresentable Gaussian component drift")
    return feature, bias


def frozen_window_weights(eta, delta, window=64):
    """Coefficients of F, B, noise_std^2/2 in the frozen-W future-window mean risk.

    B = (b - tr M)^2/2. The window covers positive updates 1,...,window.
    The formula assumes the stable frozen scalar recurrence 0 < eta/delta < 2.
    """
    if not np.isfinite([eta, delta]).all() or delta <= 0 or not 0 < eta/delta < 2:
        raise ValueError("Require positive finite rates with 0 < eta/delta < 2")
    if not isinstance(window, (int, np.integer)) or isinstance(window, (bool, np.bool_)) or window < 1:
        raise ValueError("window must be a positive integer")
    s = eta/delta
    contraction = (1-s)**2
    powers = contraction**np.arange(window)
    a = float(contraction*np.mean(powers))
    # Average the finite geometric sums directly, including s close to 0 or 2.
    noise_weight = float(s**2*np.mean(np.cumsum(powers)))
    return 1+noise_weight, a, noise_weight
