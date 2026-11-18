"""Independent time, vector field and trajectory checks for the Explorer overlay."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.integrate import solve_ivp

from src.centered_sgd import balanced_bias
from src.methods import solve_paper_population_gf
from src.model_centering import ModelCentering
from src.optimizer_gf import PopulationGFError, plan_reference, solve_reference
from src.optimizers import Optimizer, OptimizerConfig
from src.risk import population_risk


OPTIONS = {"time_max": 0.25, "points": 6, "delta": 0.05}
NUMERICS = {"evaluator": "auto", "rtol": 1e-12, "atol": 1e-14}


def settings(mode="trainable_bias", **changes):
    return dict(centering_mode=mode, batch_size=3, **OptimizerConfig(**changes).to_dict())


@pytest.mark.parametrize("mode", ["trainable_bias", "exact_centering", "oracle_recentered"])
@pytest.mark.parametrize("bias_lr", [0., 0.12])
def test_sgd_clock_and_exact_gaussian_mean_update(monkeypatch, mode, bias_lr):
    # Each coordinate is 3-node Gaussian quadrature expressed as six equally
    # weighted points. Our batch gradient is the exact conditional mean since
    # it is a polynomial of degree <= 4 in the independent Gaussian inputs.
    W = np.array([[0.4, -0.1, 0.2], [0.6, 0.5, -0.24]])
    lam = np.array([1., 0.27])
    teacher = np.array([0.91, 0.])
    nodes = np.array([-np.sqrt(3.), 0., 0., 0., 0., np.sqrt(3.)])
    X = np.sqrt(lam) * np.array(list(product(nodes, repeat=2)))
    y = (X * X) @ teacher - np.dot(lam, teacher)
    m = W.shape[1]
    b = -0.14 if mode == "trainable_bias" else None
    cfg = OptimizerConfig(lr=0.03, bias_lr=bias_lr)
    entry = settings(mode, lr=cfg.lr, bias_lr=bias_lr)
    steps = np.array([0, 2, 5, 8])
    clock, times, speed = plan_reference(entry, m, steps, OPTIONS)
    assert clock == "sgd_time"
    assert_allclose(times, steps * cfg.lr / m, rtol=2e-15)
    if b is None:
        assert speed is None
    else:
        assert_allclose(speed, m * bias_lr / cfg.lr)
    strategy = ModelCentering.resolve(mode, "normal")
    state0 = np.r_[W.ravel(), b] if b is not None else W.ravel()

    def expected_update(_, state):
        weights = state[:W.size].reshape(W.shape)
        scalar = state[-1] if b is not None else None
        _, g, u = strategy.batch_gradients(weights, scalar, X, y, lam)
        engine = Optimizer(cfg, W.shape)
        next_W = weights.copy()
        if scalar is None:
            engine.step_matrix(next_W, g)
            return (next_W - weights).ravel()
        next_b = engine.step(next_W, scalar, g, u)
        return np.r_[(next_W - weights).ravel(), next_b - scalar]

    # Capture the *actual field passed to the integrator*. Check each W entry
    # and b, with the SGD rates applied by the production optimizer above.
    from src import optimizer_gf
    scipy_rk45 = optimizer_gf.RK45
    velocities = []

    def inspect_field(rhs, t0, state, *args, **kwargs):
        velocities.append(rhs(t0, state))
        return scipy_rk45(rhs, t0, state, *args, **kwargs)

    monkeypatch.setattr(optimizer_gf, "RK45", inspect_field)
    actual = solve_reference(W, b, lam, teacher, times, bias_speed=speed, **NUMERICS)
    assert_allclose(velocities[0] * cfg.lr / m, expected_update(0., state0),
                    rtol=2e-13, atol=2e-15)
    # Integrate the exact expected update independently in units of optimizer
    # steps. Compare all risk observables at four times, not only the t=0 field.
    ode = solve_ivp(expected_update, (0., steps[-1]), state0, t_eval=steps,
                    method="DOP853", rtol=2e-13, atol=2e-15)
    assert ode.success, ode.message
    expected = [population_risk(state[:W.size].reshape(W.shape), state[-1] if b is not None else None,
                                lam, teacher, evaluator="dense", return_feature=True)
                for state in ode.y.T]
    risk, mismatch, feature = np.array(expected).T
    assert_allclose(actual["population_risk"], risk, rtol=3e-12, atol=2e-14)
    assert_allclose(actual["feature_risk"], feature, rtol=3e-12, atol=2e-14)
    assert_allclose(actual["bias_mismatch"], mismatch, rtol=2e-11, atol=3e-14)
    assert_allclose(actual["bias_risk"], .5 * mismatch**2, rtol=4e-11, atol=2e-15)


@pytest.mark.parametrize("changes", [
    {"algorithm": "momentum"}, {"algorithm": "polar"}, {"algorithm": "muon"},
    {"weight_decay": 0.1}, {"lr": 0.}, {"bias_rule": "adam"},
])
def test_independent_reference_clock(changes):
    clock, times, speed = plan_reference(settings(**changes), 8, [0, 20, 35], OPTIONS)
    assert clock == "reference_time"
    assert_array_equal(times, np.linspace(0., OPTIONS["time_max"], OPTIONS["points"]))
    assert speed == 1 / OPTIONS["delta"]


@pytest.mark.parametrize("mode", ["exact_centering", "oracle_recentered"])
def test_structural_centering_ignores_scalar_options_and_batch_size(mode):
    reference = settings(mode, lr=.06, bias_rule="adam")
    clock, times, speed = plan_reference(reference, 3, [0, 1, 4], OPTIONS)
    assert clock == "sgd_time" and speed is None
    assert_array_equal(times, [0., .02, .08])
    reference.update(batch_size=256, bias_rule="sgd", bias_lr=99.)
    assert_array_equal(plan_reference(reference, 3, [0, 1, 4], OPTIONS)[1], times)
    reference.update(algorithm="muon")
    clock, independent, speed = plan_reference(reference, 3, [0, 1, 4], OPTIONS)
    assert clock == "reference_time" and speed is None
    assert independent[-1] == OPTIONS["time_max"]


@pytest.mark.parametrize("evaluator", ["auto", "blocked", "dense"])
def test_joint_balanced_initialization_matches_workspace_and_leaves_centered_surface(evaluator):
    rng = np.random.default_rng(131)
    W = rng.normal(scale=.4, size=(12, 3))
    lam = np.arange(1, 13.)**-.45
    teacher = np.r_[np.arange(1, 6.)**-.25, np.zeros(7)]
    b = balanced_bias(W, lam)
    times = np.linspace(0., .18, 11)
    opts = {**NUMERICS, "evaluator": evaluator}
    actual = solve_reference(W, b, lam, teacher, times, bias_speed=20., **opts)
    _, legacy, e = solve_paper_population_gf(W, b, lam, np.diag(teacher), times,
                                              delta=.05, rtol=opts["rtol"], atol=opts["atol"])
    assert actual["bias_mismatch"][0] == actual["bias_risk"][0] == 0.
    assert_allclose(actual["population_risk"], legacy, rtol=2e-12, atol=2e-13)
    assert_allclose(actual["bias_mismatch"], e, rtol=2e-11, atol=2e-13)
    assert abs(actual["bias_mismatch"][-1]) > 1e-4
    centered = solve_reference(W, None, lam, teacher, times, bias_speed=None, **opts)
    assert_array_equal(centered["population_risk"], centered["feature_risk"])
    assert_array_equal(centered["bias_mismatch"], 0.)
    assert actual["feature_risk"][0] == centered["feature_risk"][0]


def test_scalar_observation_and_rk45_work_limit():
    args = (np.array([[.3]]), 1., np.ones(1), np.ones(1))
    only_initial = solve_reference(*args, [0.], bias_speed=2., **NUMERICS)
    assert_allclose(only_initial["bias_mismatch"], [1. - .3**2])
    # A sufficiently short horizon finishes in precisely one accepted step.
    short = solve_reference(*args, [0., 1e-10], bias_speed=2., max_internal_steps=1, **NUMERICS)
    assert len(short["population_risk"]) == 2
    with pytest.raises(PopulationGFError, match="limit of 1 RK45 steps") as failed:
        solve_reference(*args, [0., 1e-10, 1.], bias_speed=2., max_internal_steps=1, **NUMERICS)
    assert failed.value.partial.keys() == short.keys()
    for metric, expected in short.items():
        assert_allclose(failed.value.partial[metric], expected, rtol=3e-14, atol=1e-15)


def test_nonfinite_gf_observation_starts_with_empty_prefix():
    with pytest.raises(PopulationGFError, match="Nonfinite") as failed:
        solve_reference(np.array([[np.nan]]), None, np.ones(1), np.ones(1), [0., 1.],
                        bias_speed=None, **NUMERICS)
    assert all(len(values) == 0 for values in failed.value.partial.values())


def test_unrepresentable_sgd_clock_rejected():
    tiny = float(np.nextafter(0., 1.))
    with pytest.raises(ValueError, match="underflows"):
        plan_reference(settings(lr=tiny), 3, [0, 1], OPTIONS)
    with pytest.raises(ValueError, match="finite"):
        plan_reference(settings(lr=1., bias_lr=1e308), 10, [0, 1], OPTIONS)
    with pytest.raises(ValueError, match="underflows"):
        plan_reference(settings(lr=10., bias_lr=tiny), 1, [0, 1], OPTIONS)
    with pytest.raises(ValueError, match="Distinct GF output times"):
        plan_reference(settings(algorithm="momentum"), 2, [0, 1], {**OPTIONS, "time_max": tiny})
