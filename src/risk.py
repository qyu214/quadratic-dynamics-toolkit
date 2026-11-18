"""Diagonal-model risk, with cancellation detection and a stable residual path.

The dense risk/gradient in methods.py remains the independent reference.
See docs/PERFORMANCE.md for the identity, guard, and measured trade-offs.
"""
import numpy as np

from .methods import loss_and_gradient, population_risk_and_gradients


def teacher_diagonal(B):
    """Accept the legacy dense diagonal teacher or its compact diagonal."""
    B = np.asarray(B, dtype=float)
    if B.ndim == 1:
        return B
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError("Teacher must be a diagonal vector or square diagonal matrix")
    diag = np.diag(B)
    if np.count_nonzero(B) != np.count_nonzero(diag):
        raise ValueError("Only diagonal teachers are supported")
    return diag


def _trace_terms(W, lam, diagonal):
    rs = W.shape[1]
    SW = lam[:, None] * W
    gram = (W.T @ SW) / rs
    q = np.sum(W * SW, axis=1) / rs
    s = lam * diagonal
    a = float(np.sum(gram * gram))
    c = float(2 * np.dot(s, q))
    h = float(np.dot(s, s))
    return a - c + h, float(np.sum(q)), abs(a) + abs(c) + abs(h)


def _blocked_terms(W, lam, diagonal, block_rows):
    """Accumulate squared weighted residuals; never subtract large trace terms."""
    d, rs = W.shape
    # Cap the dominant residual scratch array at about 4 MiB by default.
    if block_rows is None:
        block_rows = min(128, max(1, (4 * 1024**2) // (8 * d)))
    if not isinstance(block_rows, int) or block_rows < 1:
        raise ValueError("block_rows must be a positive integer")
    covariance_risk = 0.0
    diag_g = np.empty(d)
    for start in range(0, d, block_rows):
        stop = min(start + block_rows, d)
        residual = (W[start:stop] @ W.T) / rs
        local, global_ = np.arange(stop - start), np.arange(start, stop)
        diag_g[start:stop] = residual[local, global_]
        residual[local, global_] -= diagonal[start:stop]
        np.square(residual, out=residual)
        residual *= lam[start:stop, None]
        residual *= lam[None, :]
        covariance_risk += float(np.sum(residual))
    return covariance_risk, np.dot(lam, diag_g)


def population_risk(W, b, lam, B, *, evaluator="auto", block_rows=None, diagnostics=None,
                    return_feature=False):
    """Return (risk, bias mismatch) without computing an unused gradient.

    auto uses a low-rank trace identity when well conditioned, falling back to
    squared residual blocks near cancellation. For rs >= d it uses blocks
    directly. No negative risk is clipped. dense calls the original reference.
    diagnostics, when supplied, is updated with evaluation/fallback counts.
    b=None means the prediction is centered by definition. return_feature appends
    the feature term computed before adding the bias component.
    """
    diagonal = teacher_diagonal(B)
    if evaluator not in ("auto", "blocked", "dense"):
        raise ValueError("risk evaluator must be 'auto', 'blocked', or 'dense'")
    if W.ndim != 2 or W.shape[0] != len(lam) or diagonal.shape != (W.shape[0],):
        raise ValueError("Incompatible weight, covariance, and teacher dimensions")

    def count(name):
        if diagnostics is not None:
            diagnostics[name] = diagnostics.get(name, 0) + 1

    if evaluator == "dense":
        count("risk_dense_evaluations")
        dense_B = np.diag(diagonal) if np.ndim(B) == 1 else B
        # Match the reference's trace arithmetic, including at exact interpolation.
        if b is None:
            feature, _ = loss_and_gradient(W, lam, dense_B)
            return (feature, 0., feature) if return_feature else (feature, 0.)
        dense = population_risk_and_gradients(W, b, lam, dense_B, return_feature=return_feature)
        return (dense[0], dense[3], dense[4]) if return_feature else (dense[0], dense[3])
    if evaluator == "auto" and W.shape[1] < W.shape[0]:
        count("risk_trace_evaluations")
        covariance_risk, trace_g, scale = _trace_terms(W, lam, diagonal)
        # Conservative roundoff screening, not an ODE tolerance or an error
        # certificate: dot products involve d/rs terms. Require margin for a
        # relative covariance-risk error of 1e-8; otherwise evaluate residuals.
        roundoff_scale = 8 * np.finfo(float).eps * sum(W.shape) * scale
        if np.isfinite(covariance_risk) and covariance_risk > roundoff_scale / 1e-8:
            return _combine(covariance_risk, trace_g, b, return_feature)
        count("risk_cancellation_fallbacks")
    count("risk_blocked_evaluations")
    feature, trace = _blocked_terms(W, lam, diagonal, block_rows)
    return _combine(feature, trace, b, return_feature)


def _combine(feature, trace, b, return_feature):
    e = 0. if b is None else float(b - trace)
    risk = feature + 0.5 * e**2
    return (risk, e, feature) if return_feature else (risk, e)
