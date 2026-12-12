"""Low-rank implementation of population gradient flow."""

from time import perf_counter

import numpy as np
from scipy.integrate import RK45, DOP853, LSODA, solve_ivp
from .risk import population_risk, teacher_diagonal


SOLVERS = {"RK45": RK45, "DOP853": DOP853, "LSODA": LSODA}


def validate_numerical_options(method, risk_evaluator, d, rs, state_storage="retained"):
    if not isinstance(method, str) or method not in SOLVERS:
        raise ValueError("method must be 'RK45', 'DOP853', or 'LSODA'")
    if risk_evaluator not in ("auto", "blocked", "dense"):
        raise ValueError("risk_evaluator must be 'auto', 'blocked', or 'dense'")
    if state_storage not in ("retained", "stream"):
        raise ValueError("state_storage must be 'retained' or 'stream'")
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
    method="RK45", risk_evaluator="auto", state_storage="retained", return_diagnostics=False,
):
    """Preserved GF with selectable SciPy method and saved-output diagnostics.

    The default return remains (times, risks, mismatch). With
    return_diagnostics=True a fourth dict reports solver work and timings.
    stream samples the same uninterrupted SciPy solver and discards W outputs;
    retained keeps solve_ivp's original t_eval storage behavior.
    """
    start = perf_counter()
    # Match SciPy's float64 state arithmetic before forming lam**2. Squaring
    # a float32 covariance first would otherwise bake lower-precision model
    # coefficients into an apparently float64 solve.
    W0 = np.asarray(W0, dtype=float)
    lam = np.asarray(lam, dtype=float)
    times = np.asarray(times, float)
    if not np.isfinite(delta) or delta <= 0 or times.ndim != 1 \
            or len(times) < 2 or times[0] < 0 or not np.isfinite(times).all() \
            or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid time grid or delta")

    d, r_s = W0.shape
    validate_numerical_options(method, risk_evaluator, d, r_s, state_storage)
    diagonal = teacher_diagonal(B)
    if lam.shape != (d,) or diagonal.shape != (d,):
        raise ValueError("Shape mismatch")
    teacher_weight = lam**2 * diagonal
    stats = dict(method=method, risk_evaluator=risk_evaluator, state_storage=state_storage,
                 state_dimension=d*r_s+1,
                 saved_points=len(times), accepted_steps=0, rhs_seconds=0., risk_seconds=0.,
                 risk_trace_evaluations=0, risk_blocked_evaluations=0,
                 risk_dense_evaluations=0, risk_cancellation_fallbacks=0,
                 peak_sample_batch_bytes=0)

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
    options = dict(rtol=rtol, atol=atol, max_step=max_step, first_step=first_step)
    risks, mismatch = np.empty(len(times)), np.empty(len(times))
    risk_teacher = B if risk_evaluator == "dense" else diagonal

    def save_batch(first, states):
        tick = perf_counter()
        stats["peak_sample_batch_bytes"] = max(stats["peak_sample_batch_bytes"], states.nbytes)
        for j in range(states.shape[1]):
            W = states[:-1, j].reshape(d, r_s)
            b = float(states[-1, j])
            risks[first+j], mismatch[first+j] = population_risk(
                W, b, lam, risk_teacher, evaluator=risk_evaluator, diagnostics=stats)
        stats["risk_seconds"] += perf_counter() - tick

    tick = perf_counter()
    if state_storage == "retained":
        sol = solve_ivp(rhs, (times[0], times[-1]), state0, t_eval=times,
                        method=CountedSolver, **options)
        if not sol.success:
            raise RuntimeError(sol.message)
        stats["integration_seconds"] = perf_counter() - tick
        stats["retained_state_bytes"] = sol.y.nbytes
        save_batch(0, sol.y)
    else:
        # No restarts or integration chunks: retain the solver's adaptive step
        # history. Only dense-output sampling is batched (about 4 MiB, at least
        # one state). As in solve_ivp, form an interpolant only for sampled steps.
        sol = CountedSolver(rhs, times[0], state0, times[-1], **options)
        index = 0
        batch_size = min(32, max(1, (4 * 1024**2) // state0.nbytes))
        while sol.status == "running":
            message = sol.step()
            if sol.status == "failed":
                raise RuntimeError(message)
            stop = int(np.searchsorted(times, sol.t, side="right"))
            if stop > index:
                interpolant = sol.dense_output()
                for first in range(index, stop, batch_size):
                    states = interpolant(times[first:min(first+batch_size,stop)])
                    save_batch(first, states)
                    del states
                del interpolant
                index = stop
        if index != len(times):
            raise RuntimeError("Solver finished before sampling all requested times")
        stats["integration_seconds"] = perf_counter() - tick - stats["risk_seconds"]
        stats["retained_state_bytes"] = 0

    stats.update(nfev=int(sol.nfev), njev=int(sol.njev), nlu=int(sol.nlu))
    stats["runtime_seconds"] = perf_counter() - start
    result = (sol.t if state_storage == "retained" else times.copy(), risks, mismatch)
    return (*result, stats) if return_diagnostics else result
