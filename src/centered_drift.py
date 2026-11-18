"""Exact conditional Gaussian feature-risk drift for one exact-centered SGD update."""
import numpy as np

from .centered_sgd import _state, _teacher
from .conditional_descent import _QuadraticMoments


def centered_coefficients(W, lam, teacher, *, noise_std=0.):
    """Return [-G, C2, C3, C4] in ascending powers of the raw matrix rate.

    One fresh Gaussian example, half-squared sample loss, diagonal covariance,
    centered teacher and prediction, optional independent Gaussian label noise.
    The output is deterministic. Pass it to conditional_descent.descent_bounds
    for the first connected interval of strict expected feature-risk descent.
    The dense mixed-moment contractions are intended for small states.
    """
    W, lam = _state(W, lam)
    teacher = _teacher(teacher, lam)
    if not np.isfinite(W).all() or not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Expected finite weights and finite nonnegative noise_std")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        m = W.shape[1]
        h = 2. / m
        S = np.diag(lam)
        root = np.sqrt(lam)
        gram = (W @ W.T) / m
        M = root[:, None] * gram * root
        # Subtract the teacher before whitening to preserve exact interpolation.
        A = root[:, None] * (gram - np.diag(teacher)) * root
        B = S @ M + M @ S
        C = S @ M @ S

        # With u=M z, v=S z and w=S M z, each named form represents the
        # indicated scalar, e.g. uBv = u.T @ B @ v. Symmetrize before using
        # quadratic-form cumulants. Full coefficient expansion is in the note.
        forms = {
            "p": M, "uu": M @ M, "vv": S @ S, "uv": M @ S,
            "uBv": M @ B @ S, "vAv": S @ A @ S, "wAv": M @ S @ A @ S,
            "wv": M @ S @ S, "uw": M @ S @ M, "uCv": M @ C @ S,
            "vBv": S @ B @ S, "wBv": M @ S @ B @ S,
            "ww": M @ S @ S @ M, "vCv": S @ C @ S, "wCv": M @ S @ C @ S,
        }
        # The general Gaussian cumulant implementation uses one character per form.
        keys = dict(zip(forms, "abcdefghijklmno", strict=True))
        matrices = {keys[name]: (matrix + matrix.T) / 2 for name, matrix in forms.items()}
        matrices["q"] = A
        gaussian = _QuadraticMoments(matrices, residual_mean=0., noise_variance=noise_std**2)

        def moment(q_power, *names):
            return gaussian(q_power, "".join(keys[name] for name in names))

        grad = (4./m) * root[:, None] * (A @ (root[:, None] * W))
        linear_norm = (2*moment(2, "uu", "vv") + 2*moment(2, "uv", "uv")
                       - 4*moment(2, "uBv") + np.sum(B*B)*moment(2))
        residual_quadratic = (moment(2, "p", "vAv") - 2*moment(2, "wAv")
                              + np.sum(A*C)*moment(2))
        linear_quadratic = (2*moment(3, "p", "uv", "vv") - 2*moment(3, "uv", "wv")
                            - 2*moment(3, "uw", "vv") + 2*moment(3, "uCv")
                            - moment(3, "p", "vBv") + 2*moment(3, "wBv")
                            - np.sum(B*C)*moment(3))
        quadratic_norm = (moment(4, "p", "p", "vv", "vv") - 4*moment(4, "p", "vv", "wv")
                          + 2*moment(4, "wv", "wv") + 2*moment(4, "vv", "ww")
                          + 2*moment(4, "p", "vCv") - 4*moment(4, "wCv")
                          + np.sum(C*C)*moment(4))
        result = np.array([-np.sum(grad*grad), h**2 * (linear_norm + 2*residual_quadratic),
                           -2*h**3 * linear_quadratic, h**4 * quadratic_norm])
    if not np.isfinite(result).all():
        raise FloatingPointError("Unrepresentable exact-centered Gaussian drift coefficients")
    return result
