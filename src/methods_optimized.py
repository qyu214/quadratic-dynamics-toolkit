"""Low-rank implementation of population gradient flow."""

from time import perf_counter

import numpy as np
from scipy.integrate import RK45, DOP853, LSODA, solve_ivp
from .risk import population_risk, teacher_diagonal


SOLVERS = {"RK45": RK45, "DOP853": DOP853, "LSODA": LSODA}


def validate_numerical_options(method, risk_evaluator, d, rs):
    if not isinstance(method, str) or method not in SOLVERS:
        raise ValueError("method must be 'RK45', 'DOP853', or 'LSODA'")
    if risk_evaluator not in ("auto", "blocked", "dense"):
        raise ValueError("risk_evaluator must be 'auto', 'blocked', or 'dense'")
    # LSODA's stiff branch uses a dense finite-difference Jacobian here. No
    # band structure is available for this coupled full-matrix student.
    if method == "LSODA" and d * rs + 1 > 2048:
        raise ValueError("LSODA is restricted to <= 2048 state variables because its "
                         "dense Jacobian scales quadratically; use RK45 or DOP853")


def low_rank_field(W, b, lam, teacher_weight):
    r_s = W.shape[1]

    SW = lam[:, None] * W
    gram = W.T @ SW
    e = b - np.sum(W * SW) / r_s

    dW = (
        -(4.0 / r_s) * (SW @ gram)
        + 4.0 * teacher_weight[:, None] * W
        + 2.0 * e * SW
    )

    return dW, e


def solve_paper_population_gf_optimized(
    W0, b0, lam, B, times, *,
    delta=0.05, rtol=1e-6, atol=1e-8, max_step=np.inf, first_step=None,
    method="RK45", risk_evaluator="auto", return_diagnostics=False,
):
    """Preserved GF with selectable SciPy method and saved-output diagnostics.

    The default return remains (times, risks, mismatch). With
    return_diagnostics=True a fourth dict reports solver work and timings.
    """
    start = perf_counter()
    times = np.asarray(times, float)
    if not np.isfinite(delta) or delta <= 0 or times.ndim != 1 \
            or len(times) < 2 or times[0] < 0 or not np.isfinite(times).all() \
            or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid time grid or delta")

    d, r_s = W0.shape
    validate_numerical_options(method, risk_evaluator, d, r_s)
    diagonal = teacher_diagonal(B)
    if lam.shape != (d,) or diagonal.shape != (d,):
        raise ValueError("Shape mismatch")
    teacher_weight = lam**2 * diagonal
    stats = dict(method=method, risk_evaluator=risk_evaluator, state_dimension=d*r_s+1,
                 saved_points=len(times), accepted_steps=0, rhs_seconds=0., risk_seconds=0.,
                 risk_trace_evaluations=0, risk_blocked_evaluations=0,
                 risk_dense_evaluations=0, risk_cancellation_fallbacks=0)

    class CountedSolver(SOLVERS[method]):
        def step(self):
            message = super().step()
            if self.status != "failed":
                stats["accepted_steps"] += 1
            return message

    def rhs(t, state):
        W = state[:-1].reshape(d, r_s)
        b = float(state[-1])
        tick = perf_counter()
        dW, e = low_rank_field(W, b, lam, teacher_weight)
        stats["rhs_seconds"] += perf_counter() - tick
        return np.r_[dW.ravel(), -e / delta]

    state0 = np.r_[W0.ravel(), float(b0)]
    tick = perf_counter()
    sol = solve_ivp(
        rhs, (times[0], times[-1]), state0,
        t_eval=times, rtol=rtol, atol=atol, method=CountedSolver,
        max_step=max_step, first_step=first_step,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    stats.update(integration_seconds=perf_counter()-tick, nfev=int(sol.nfev),
                 njev=int(sol.njev), nlu=int(sol.nlu), retained_state_bytes=sol.y.nbytes)

    risks = np.empty(len(sol.t))
    mismatch = np.empty(len(sol.t))

    risk_teacher = B if risk_evaluator == "dense" else diagonal
    tick = perf_counter()
    for i in range(len(sol.t)):
        W = sol.y[:-1, i].reshape(d, r_s)
        b = float(sol.y[-1, i])
        risks[i], mismatch[i] = population_risk(
            W, b, lam, risk_teacher, evaluator=risk_evaluator, diagnostics=stats)

    stats["risk_seconds"] = perf_counter() - tick
    stats["runtime_seconds"] = perf_counter() - start
    result = (sol.t, risks, mismatch)
    return (*result, stats) if return_diagnostics else result
