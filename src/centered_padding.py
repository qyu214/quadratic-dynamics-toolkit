"""Small controlled, head-supported states for exact-centered online SGD."""
import numpy as np

from .centered_sgd import centered_batch_loss_and_gradient, centered_prediction


def controlled_model(name):
    """Return fresh (W, covariance diagonal, teacher diagonal) for a named witness."""
    # Equal sum and squared sum, different fourth powers, by integer arithmetic.
    spread = np.array([1, 73, 73]) / 100
    spike = np.array([25, 25, 97]) / 100
    tails = {"head": np.empty(0), "spread": spread, "spike": spike,
             "sqrt_spread": np.sqrt(spread), "sqrt_spike": np.sqrt(spike)}
    if name not in tails:
        raise ValueError(f"Unknown model {name!r}; expected one of {tuple(tails)}")
    tail = tails[name]
    lam = np.r_[1., .75, tail]
    teacher = np.r_[.8, .8, np.zeros(len(tail))]
    W = np.vstack(([[.6, -.2], [.3, .5]], np.zeros((len(tail), 2))))
    return W, lam, teacher


def head_conditional_injection(W, lam, teacher, x, tail, *, noise=0.):
    """Quartic coefficients of E_tail[F_padded' - F_head' | x_head, noise].

    The initial student and teacher are zero outside the supplied head. The
    coefficients use the raw matrix learning rate in W' = W - eta * g.
    """
    W, lam, teacher, x, tail = map(np.asarray, (W, lam, teacher, x, tail))
    if (W.ndim != 2 or min(W.shape) < 1 or lam.shape != (len(W),) or teacher.shape != lam.shape
            or x.shape != lam.shape or tail.ndim != 1 or np.any(lam <= 0) or np.any(tail <= 0)
            or not all(np.isfinite(a).all() for a in (W, lam, teacher, x, tail, noise))):
        raise ValueError("Expected compatible finite head data and positive covariance eigenvalues")
    m = W.shape[1]
    y = np.array([x**2 @ teacher - lam @ teacher + noise])
    q = (centered_prediction(W, x[None], lam) - y).item()
    _, g = centered_batch_loss_and_gradient(W, x[None], y, lam)
    whitening = np.sqrt(lam[:, None] / m)
    a = 2 * q * (W.T @ x) / (m * np.sqrt(m))
    u, v = (whitening * W) @ a, (whitening * g) @ a
    s2, s4 = np.sum(tail**2), np.sum(tail**4)
    return np.array([0., 2*s2*(u @ u), -4*s2*(u @ v),
                     2*s2*(v @ v) + (s2**2 + 2*s4)*(a @ a)**2])
