import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.sgd_spectral_study import Study, classify_trace, mean_interval, wilson_interval
from src.dgps import make_diagonal_spectrum
from src.sgd import SGDConfig, SGDStabilityError, solve_minibatch_sgd
from src.sgd_experiments import initial_state


def spec():
    return json.loads((Path(__file__).resolve().parents[1]/"configs/sgd_spectral_study.json").read_text())


def test_design_constraint_budgets_and_observation_grids():
    study = Study(spec())
    assert len(study.models) == 9 and len(study.conditions) == 162
    for c in study.conditions:
        m, s = c["model"], SGDConfig(**c["sgd"])
        assert m["alpha"] >= 0 and np.isclose(m["alpha"]+m["beta"], .7)
        if c["protocol"] == "fixed_time":
            assert c["final_time"] == 2.
            np.testing.assert_allclose(s.saved_steps()*s.learning_rate, np.linspace(0, 2, 21), atol=1e-15)
        else:
            assert c["samples"] == 65536
            np.testing.assert_array_equal(s.saved_steps()*s.batch_size, np.arange(33)*2048)
    assert {c["final_time"] for c in study.conditions if c["protocol"] == "fixed_budget"} != {2.}


def test_initializations_match_across_beta_without_changing_seed_convention():
    states = {}
    for cfg in Study(spec()).models:
        W, b, seed = initial_state(cfg, 5)
        if cfg.d in states:
            old_W, old_b, old_seed = states[cfg.d]
            np.testing.assert_array_equal(W, old_W)
            assert b == old_b and seed == old_seed
        states[cfg.d] = W, b, seed


def test_observer_does_not_change_rng_updates_or_exact_risk():
    cfg = Study(spec()).models[0]
    W, b, _ = initial_state(cfg, 0)
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    s = SGDConfig(steps=13, save_every=4, noise_std=.5)
    points = []
    a = solve_minibatch_sgd(W, b, lam, B, s)
    observed = solve_minibatch_sgd(W, b, lam, B, s, observer=lambda *row: points.append(row))
    np.testing.assert_array_equal(a.final_W, observed.final_W)
    assert a.final_b == observed.final_b
    np.testing.assert_array_equal(points, np.column_stack([a.steps, a.risks, a.bias_mismatch]))
    with pytest.raises(ValueError, match="observer"):
        solve_minibatch_sgd(W, b, lam, B, s, observer=5)


def test_observer_preserves_finite_prefix_when_run_fails():
    cfg = Study(spec()).models[0]
    W, b, _ = initial_state(cfg, 0)
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    points = []
    with pytest.warns(RuntimeWarning), pytest.raises(SGDStabilityError) as failure:
        solve_minibatch_sgd(W, b, lam, B, SGDConfig(learning_rate=10., batch_size=1, steps=30, save_every=1),
                            observer=lambda *row: points.append(row))
    assert points[0][0] == 0 and points[-1][0] < failure.value.step
    assert np.isfinite(points).all()


def test_classification_prefixes_and_threshold_sensitivity():
    trace = [(0, 2., 0.), (1, 3., 1.), (2, 30., 3.), (3, 3e8, 2e4)]
    assert classify_trace(trace, 4, 1, 10) == "stable_observed"
    assert classify_trace(trace, 4, 2, 10) == "exploding_finite"
    assert classify_trace(trace, 4, 2, 100) == "stable_observed"
    assert classify_trace(trace, 4, 4, 10) == "nonfinite"
    with pytest.raises(ValueError):
        classify_trace(trace, None, 5, 10)


def test_uncertainty_does_not_treat_missing_replicates_as_zero_or_success():
    complete = mean_interval([1., 2., 3.], 3)
    assert complete["mean"] == 2. and complete["ci95_low"] < 2 < complete["ci95_high"]
    partial = mean_interval([1., 2.], 3)
    assert partial["mean_available"] == 1.5 and np.isnan(partial["mean"]) and np.isnan(partial["ci95_high"])
    with pytest.raises(ValueError):
        mean_interval([1., np.inf], 2)
    lo, hi = wilson_interval(0, 32)
    assert lo == 0. and .10 < hi < .11
    lo, hi = wilson_interval(32, 32)
    assert .89 < lo < .90 and hi == 1.


@pytest.mark.parametrize("key,value", [("replicates", 1), ("sample_budget", 65537),
    ("time_intervals", 31), ("learning_rates", [.0013]), ("batch_sizes", [32, 32]),
    ("noise_std", -1), ("base", {"d": 256}), ("constraint", {"relation":"alpha+beta","c":.7,"beta_values":[.8]})])
def test_invalid_study_settings(key, value):
    s = spec()
    s[key] = value
    with pytest.raises(ValueError):
        Study(s)
