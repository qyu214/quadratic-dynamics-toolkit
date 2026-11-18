"""Finite-horizon path and rate diagnostics for the Explorer's online SGD output."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy.stats import beta

from .optimizer_experiments import _statistics


def _window_mean(window):
    """Nonnegative risk averages can be finite even when their sum overflows."""
    peak = float(np.max(window))
    return float(np.mean(window / peak) * peak) if peak else 0.0


def classify_path(steps, risks, status, horizon):
    """Classify a single path sampled after every update, including its initial state.

    A failed run supplies its contiguous finite prefix; the failed step has no risk
    value. An excursion is detected anywhere in this prefix. Full-horizon progress
    and trend flags are undefined for failures, which always count as joint failures.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 4:
        raise ValueError("The trend rule requires a horizon of at least four updates")
    complete = status in ("bounded_finite", "exploding_finite")
    if not complete and status not in ("nonfinite", "numerical_failure"):
        raise ValueError(f"Unknown Explorer run status {status!r}")
    steps = np.asarray(steps)
    risks = np.asarray(risks, dtype=np.float64)
    if (risks.ndim != 1 or steps.shape != risks.shape
            or not np.array_equal(steps, np.arange(risks.size))):
        raise ValueError("Supply every step from 0 through the last finite risk, in order")
    if not np.all(np.isfinite(risks)) or np.any(risks < 0):
        raise ValueError("The saved finite prefix must contain finite nonnegative risks")
    if risks.size > horizon + 1 or complete != (risks.size == horizon + 1):
        raise ValueError("Run status and observed length disagree with the requested horizon")

    initial = float(risks[0]) if risks.size else None
    peak = float(risks.max()) if risks.size else None
    crossings = np.flatnonzero(risks / max(1., initial) > 10.) if risks.size else []
    up = int(np.count_nonzero(risks[1:] > risks[:-1]))
    down = int(np.count_nonzero(risks[1:] < risks[:-1]))

    # Four contiguous post-update windows. Earlier quarters get one extra update
    # when N is not divisible by four. Summarize only fully observed windows.
    width, remainder = divmod(int(horizon), 4)
    windows = []
    start = 1
    for quarter in range(4):
        stop = start + width + (quarter < remainder)
        windows.append(_window_mean(risks[start:stop]) if stop <= risks.size else None)
        start = stop

    terminal = float(risks[-1]) if complete else None
    net = sustained = temporary = endpoint_only = None
    trend = "incomplete"
    if complete:
        net = terminal < initial
        benchmark = min(initial, windows[0])
        sustained = windows[2] < benchmark and windows[3] < benchmark
        temporary = bool(np.any(risks[1:] < initial)) and not net and not sustained
        endpoint_only = net and not sustained
        if sustained:
            trend = "sustained_with_net_progress" if net else "sustained_with_endpoint_rebound"
        elif net:
            trend = "net_without_sustained_trend"
        elif temporary:
            trend = "temporary_dip"
        else:
            trend = "no_observed_progress"

    return dict(
        horizon=int(horizon), status=status, complete=complete, nonfinite=status == "nonfinite",
        numerical_failure=status == "numerical_failure", last_finite_step=risks.size - 1,
        failure_step=None if complete else risks.size, initial_risk=initial,
        terminal_risk=terminal, peak_risk=peak, finite_excursion=bool(len(crossings)),
        first_excursion_step=int(crossings[0]) if len(crossings) else None,
        up_steps=up, down_steps=down,
        **{f"mean_q{index}": mean for index, mean in enumerate(windows, 1)},
        net_progress=net, sustained_down=sustained, temporary_dip=temporary,
        endpoint_only_progress=endpoint_only, trend=trend,
        success=bool(complete and not len(crossings) and net and sustained),
    )


def _binomial_bounds(k, n, confidence):
    """Two-sided equal-tailed and one-sided exact Clopper–Pearson bounds."""
    alpha = 1. - confidence
    tails = [alpha/2, alpha]
    low, lcb = beta.ppf(tails, k, n-k+1) if k else (0., 0.)
    high, ucb = beta.isf(tails, k+1, n-k) if k < n else (1., 1.)
    return float(low), float(high), float(lcb), float(ucb)


def summarize_rate(paths, target=.70, confidence=.95):
    """Summarize independent replicate paths for one model, matrix rate and seed split.

    Progress and trend component frequencies are conditional on completion. The
    composite success probability includes every planned path. Exact binomial
    intervals are pointwise at the specified confidence. Terminal mean risk uses
    the Explorer's complete-cohort 95% t interval, including finite excursions.
    """
    if not 0 < confidence < 1 or not 0 < target < 1:
        raise ValueError("confidence and target must lie strictly between zero and one")
    frame = pd.DataFrame(paths)
    n = len(frame)
    if not n or frame.horizon.nunique(dropna=False) != 1:
        raise ValueError("Supply one nonempty cohort sharing a single horizon")
    if "replicate" in frame and not frame.replicate.is_unique:
        raise ValueError("Duplicate replicate in rate cohort")
    if frame.success.isna().any() or frame.complete.isna().any():
        raise ValueError("Every path must have a completion and joint-success flag")
    successes = int(frame.success.sum())
    low, high, lcb, ucb = _binomial_bounds(successes, n, confidence)
    n_completed = int(frame.complete.sum())
    final = frame.loc[frame.complete, "terminal_risk"].to_numpy(dtype=float)
    if not np.isfinite(final).all():
        raise ValueError("Each completed replicate must have a finite terminal risk")
    estimate = _statistics(final, n)
    result = dict(
        n=n, n_completed=n_completed, successes=successes, success_fraction=successes/n,
        success_low=low, success_high=high, success_lcb=lcb, success_ucb=ucb,
        success_confidence=confidence, target=target, qualifies=lcb >= target,
        rate_evidence=("supported" if lcb >= target else "below_target" if ucb < target
                       else "inconclusive"),
        mean_risk=estimate[0], risk_low=estimate[1], risk_high=estimate[2], risk_confidence=.95,
    )
    for flag in ("nonfinite", "numerical_failure", "finite_excursion", "net_progress",
                 "sustained_down", "temporary_dip", "endpoint_only_progress"):
        observed = frame[flag].dropna()
        count = int(observed.sum())
        result["n_"+flag] = count
        result[flag+"_denominator"] = len(observed)
        result[flag+"_low"], result[flag+"_high"] = (
            _binomial_bounds(count, len(observed), confidence)[:2]
            if len(observed) else (np.nan, np.nan)
        )
    return result


def reliable_boundary(rates, qualifies):
    """Highest qualifying tested rate and its next tested neighbor, without monotonicity.

    qualifying_intervals are consecutive *grid* runs and do not certify intermediate
    rates. An unqualified neighbor may be inconclusive. An entirely unqualified grid
    gives no estimate of the upper boundary.
    """
    rates = np.asarray(rates, dtype=float)
    qualifies = np.asarray(qualifies)
    if (rates.ndim != 1 or not len(rates) or qualifies.shape != rates.shape
            or not np.isfinite(rates).all() or np.any(rates <= 0)
            or len(np.unique(rates)) != len(rates) or qualifies.dtype != np.bool_):
        raise ValueError("Supply distinct positive finite rates with one boolean decision each")
    order = np.argsort(rates)
    rates, qualifies = rates[order], qualifies[order]
    indices = np.flatnonzero(qualifies)
    intervals = []
    for group in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
        if group.size:
            intervals.append([float(rates[group[0]]), float(rates[group[-1]])])
    highest = float(rates[indices[-1]]) if indices.size else None
    next_rate = None
    status = "none_qualify"
    if indices.size:
        if indices[-1] == len(rates) - 1:
            status = "upper_grid_limit"
        else:
            status = "next_rate_unqualified"
            next_rate = float(rates[indices[-1]+1])
    return dict(highest_qualifying=highest, next_higher=next_rate, status=status,
                reentry=len(intervals) > 1, qualifying_rates=rates[indices].tolist(),
                qualifying_intervals=intervals)
