"""Population GF references for the Optimizer Explorer, in toolkit time."""
import numpy as np
from scipy.integrate import RK45

from .centered_sgd import balanced_bias, centered_population_gf_rhs
from .methods_optimized import low_rank_field
from .risk import population_risk, teacher_diagonal


class PopulationGFError(RuntimeError):
    """Numerical integration failure with all completed scalar observations."""

    def __init__(self, message, partial):
        super().__init__(message)
        self.partial = partial


def plan_reference(entry, rs, saved_steps, options):
    """Return the clock, saved GF times and joint bias speed (None for W-only).

    With raw Euclidean matrix/scalar SGD rates eta and gamma, a conditional
    mean update is one Euler increment of the toolkit field at dt = eta/rs,
    with inverse bias timescale gamma/dt. Mini-batch averaging leaves both
    conditional means unchanged.
    """
    joint = entry["centering_mode"] == "trainable_bias"
    eta = entry["lr"]
    ordinary = (entry["algorithm"] == "sgd" and eta > 0 and entry["weight_decay"] == 0
                and (not joint or entry["bias_rule"] == "sgd"))
    if ordinary:
        dt = eta / rs
        if dt == 0:
            raise ValueError("SGD time increment eta / rs underflows float64")
        with np.errstate(over="ignore"):
            times = np.asarray(saved_steps, dtype=float) * dt
        speed = entry["bias_lr"] / dt if joint else None
        if joint and entry["bias_lr"] > 0 and speed == 0:
            raise ValueError("Positive SGD inverse bias timescale underflows float64")
        clock = "sgd_time"
    else:
        times = np.linspace(0., options["time_max"], options["points"])
        speed = 1. / options["delta"] if joint else None
        clock = "reference_time"
    if not np.isfinite(times).all() or (speed is not None and not np.isfinite(speed)):
        raise ValueError("GF output times and inverse bias timescale must be finite")
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("Distinct GF output times cannot be represented at float64 precision")
    return clock, times, speed


def solve_reference(W0, b0, lam, teacher, times, *, bias_speed, evaluator, rtol, atol,
                    max_internal_steps=100_000):
    """Sample scalar observables from one uninterrupted RK45 integration.

    The joint field accepts a zero inverse timescale for a frozen scalar. A
    structurally centered model carries just W in the ODE state. The two
    estimators for this model have the same population field.
    """
    W0 = np.asarray(W0, dtype=float)
    lam = np.asarray(lam, dtype=float)
    teacher = teacher_diagonal(teacher)
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not len(times) or times[0] != 0.
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("GF output times must start at zero and increase strictly")
    joint = b0 is not None
    if joint != (bias_speed is not None):
        raise ValueError("A joint reference requires both an initial bias and a bias speed")
    if joint and (not np.isfinite(b0) or not np.isfinite(bias_speed) or bias_speed < 0):
        raise ValueError("Expected a finite initial bias and a finite nonnegative bias speed")
    teacher_weight = lam**2 * teacher

    def rhs(_, state):
        W = state[:W0.size].reshape(W0.shape)
        if joint:
            dW, e = low_rank_field(W, state[-1], lam, teacher_weight)
            return np.r_[dW.ravel(), -bias_speed * e]
        return centered_population_gf_rhs(W, lam, teacher, time_scale="toolkit").ravel()

    fields = ("population_risk", "feature_risk", "bias_mismatch", "bias_risk")
    result = {key: np.empty(len(times)) for key in fields}
    # Match the Explorer's exact zero at a balanced initial condition. After
    # that instant the joint scalar evolves independently of the student trace.
    balanced_start = joint and b0 == balanced_bias(W0, lam)

    def observe(i, state):
        W = state[:W0.size].reshape(W0.shape)
        b = state[-1] if joint and not (i == 0 and balanced_start) else None
        risk, e, feature = population_risk(W, b, lam, teacher, evaluator=evaluator, return_feature=True)
        values = (risk, feature, e, 0.5 * e**2)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite population GF risk or mismatch")
        for key, value in zip(fields, values):
            result[key][i] = value

    state0 = np.r_[W0.ravel(), b0] if joint else W0.ravel()
    i = 0
    try:
        observe(i, state0)
        i += 1
        if i == len(times):
            return result
        solver = RK45(rhs, 0., state0, times[-1], rtol=rtol, atol=atol)
        accepted = 0
        while solver.status == "running":
            if accepted >= max_internal_steps:
                raise RuntimeError(f"Population GF exceeded its limit of {max_internal_steps} RK45 steps")
            message = solver.step()
            if solver.status == "failed":
                raise RuntimeError(f"Population GF integration failed: {message}")
            accepted += 1
            stop = int(np.searchsorted(times, solver.t, side="right"))
            if i < stop:
                interpolate = solver.dense_output()
                while i < stop:
                    observe(i, interpolate(times[i]))
                    i += 1
    except (FloatingPointError, OverflowError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        raise PopulationGFError(str(exc), {key: series[:i].copy() for key, series in result.items()}) from exc
    return result
