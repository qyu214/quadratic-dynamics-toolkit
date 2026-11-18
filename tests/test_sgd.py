"""Independent algebraic and stochastic-process checks for the experimental path."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from src.dgps import make_diagonal_spectrum
from src.methods import population_risk_and_gradients
from src.methods_optimized import low_rank_field, solve_paper_population_gf_optimized
from src.sgd import (SGDConfig, SGDStabilityError, batch_loss_and_gradients,
                     batch_seed_sequences, sample_batch, solve_minibatch_sgd)


def state(d=3, rs=2, r=2):
    rng = np.random.default_rng(19)
    lam, B = make_diagonal_spectrum(d, .3, .4, r)
    return rng.normal(0, .3, (d, rs)), -.2, lam, B


def test_sample_gradient_matches_finite_differences():
    W, b, lam, B = state()
    X, y = sample_batch(np.random.default_rng(3), np.random.default_rng(4), 17, lam, B, .7)
    loss, gw, gb = batch_loss_and_gradients(W, b, X, y)
    eps = 1e-6
    for index in np.ndindex(W.shape):
        perturbation = np.zeros_like(W)
        perturbation[index] = eps
        difference = (batch_loss_and_gradients(W+perturbation, b, X, y)[0] -
                      batch_loss_and_gradients(W-perturbation, b, X, y)[0]) / (2*eps)
        np.testing.assert_allclose(gw[index], difference, rtol=2e-8, atol=2e-10)
    difference = (batch_loss_and_gradients(W, b+eps, X, y)[0] -
                  batch_loss_and_gradients(W, b-eps, X, y)[0]) / (2*eps)
    np.testing.assert_allclose(gb, difference, rtol=2e-8, atol=2e-10)
    # A mini-batch averages losses/gradients, never sums them.
    single = [batch_loss_and_gradients(W, b, X[i:i+1], y[i:i+1]) for i in range(len(X))]
    for actual, column in ((loss, 0), (gw, 1), (gb, 2)):
        np.testing.assert_allclose(actual, np.mean([s[column] for s in single], axis=0), atol=1e-14)


@pytest.mark.parametrize("r", [1, 3])
@pytest.mark.parametrize("noise_std", [0., .7])
def test_gaussian_quadrature_matches_dense_population_loss_gradients_and_gf(r, noise_std):
    W, b, lam, B = state(r=r)
    # 3-point Gaussian quadrature integrates the degree <=4 polynomials exactly.
    nodes, weights = np.polynomial.hermite_e.hermegauss(3)
    weights /= np.sqrt(2*np.pi)
    expected_loss, expected_gw, expected_gb = 0., np.zeros_like(W), 0.
    for indices in product(range(3), repeat=4):
        weight = np.prod(weights[list(indices)])
        x = nodes[list(indices[:3])] * np.sqrt(lam)
        y = np.dot(x*x, B) - np.dot(lam, B) + noise_std * nodes[indices[3]]
        loss, gw, gb = batch_loss_and_gradients(W, b, x[None, :], np.array([y]))
        expected_loss += weight * loss
        expected_gw += weight * gw
        expected_gb += weight * gb
    risk, gw, gb, _ = population_risk_and_gradients(W, b, lam, np.diag(B))
    np.testing.assert_allclose(expected_loss, risk + noise_std**2/2, rtol=2e-14, atol=2e-15)
    np.testing.assert_allclose(expected_gw, gw, rtol=2e-14, atol=2e-15)
    np.testing.assert_allclose(expected_gb, gb, rtol=2e-14, atol=2e-15)
    field, e = low_rank_field(W, b, lam, lam**2*B)
    np.testing.assert_allclose(-W.shape[1] * expected_gw, field, rtol=2e-14, atol=2e-15)
    np.testing.assert_allclose(-expected_gb/.05, -e/.05, rtol=2e-14)


def test_update_scaling_shared_preupdate_state_and_input_immutability():
    W, b, lam, B = state()
    before = W.copy()
    cfg = SGDConfig(steps=1, batch_size=11, noise_std=.3, save_every=9)
    sx, sn = batch_seed_sequences(cfg.seed, 3, 2, 0)
    rngs = [np.random.default_rng(np.random.SeedSequence(s)) for s in (sx, sn)]
    X, y = sample_batch(*rngs, cfg.batch_size, lam, B, cfg.noise_std)
    _, gw, gb = batch_loss_and_gradients(W, b, X, y)
    trajectory = solve_minibatch_sgd(W, b, lam, B, cfg)
    np.testing.assert_array_equal(W, before)
    np.testing.assert_array_equal(trajectory.final_W, W - cfg.learning_rate*2*gw)
    assert trajectory.final_b == b - cfg.learning_rate/.05*gb
    np.testing.assert_array_equal(trajectory.steps, [0, 1])
    np.testing.assert_array_equal(trajectory.times, [0, cfg.learning_rate])
    risk, _, _, e = population_risk_and_gradients(trajectory.final_W, trajectory.final_b, lam, np.diag(B))
    np.testing.assert_allclose([trajectory.risks[-1], trajectory.bias_mismatch[-1]], [risk, e], rtol=1e-14)


def test_seed_and_observation_frequency_reproducibility():
    W, b, lam, B = state()
    cfg = SGDConfig(steps=23, save_every=1, noise_std=.2)
    a = solve_minibatch_sgd(W, b, lam, B, cfg)
    b_run = solve_minibatch_sgd(W, b, lam, B, cfg)
    coarse = solve_minibatch_sgd(W, b, lam, B, replace(cfg, save_every=7))
    np.testing.assert_array_equal(a.risks, b_run.risks)
    np.testing.assert_array_equal(a.final_W, coarse.final_W)
    np.testing.assert_array_equal(a.risks[coarse.steps], coarse.risks)
    other = solve_minibatch_sgd(W, b, lam, B, replace(cfg, seed=7))
    assert not np.array_equal(a.final_W, other.final_W)
    dense = solve_minibatch_sgd(W, b, lam, B, cfg, risk_evaluator="dense")
    np.testing.assert_array_equal(a.final_W, dense.final_W)
    np.testing.assert_allclose(a.risks, dense.risks, rtol=1e-14, atol=1e-15)


def test_noise_stream_is_independent_of_covariates():
    _, _, lam, B = state()
    def draw(scale):
        x, noise = np.random.default_rng(1), np.random.default_rng(2)
        return [sample_batch(x, noise, 20, lam, B, scale) for _ in range(3)]
    for (x0, y0), (x1, y1), (x2, y2) in zip(draw(0.), draw(.5), draw(1.)):
        np.testing.assert_array_equal(x0, x1)
        np.testing.assert_array_equal(x0, x2)
        np.testing.assert_allclose(y1-y0, .5*(y2-y0), atol=1e-15)


def test_population_batch_euler_limit_matches_gf(monkeypatch):
    W, b, lam, B = state()
    # Uniform cubature: repeated zeros give P(0)=2/3, P(+-sqrt(3))=1/6.
    X = np.array(list(product([0., 0., 0., 0., np.sqrt(3), -np.sqrt(3)], repeat=3))) * np.sqrt(lam)
    y = (X*X) @ B - np.dot(lam, B)
    monkeypatch.setattr("src.sgd.sample_batch", lambda *args: (X, y))
    times = np.linspace(0, .2, 21)
    gf = solve_paper_population_gf_optimized(W, b, lam, B, times, rtol=1e-11, atol=1e-13)
    errors = []
    for h in (.005, .0025, .00125):
        trajectory = solve_minibatch_sgd(W, b, lam, B, SGDConfig(
            learning_rate=h, steps=round(.2/h), save_every=round(.01/h), batch_size=len(X)))
        errors.append(np.linalg.norm(trajectory.risks-gf[1]))
    assert errors[1] < .55 * errors[0] and errors[2] < .55 * errors[1]


def test_zero_risk_solution_uses_stable_evaluator():
    lam, B = make_diagonal_spectrum(16, .35, .35, 8)
    W = np.zeros((16, 8))
    W[np.arange(8), np.arange(8)] = np.sqrt(8*B[:8])
    b = float(np.dot(lam, B))
    result = solve_minibatch_sgd(W, b, lam, B, SGDConfig(steps=30, save_every=1))
    assert np.max(result.risks) < 1e-25
    assert result.diagnostics["risk_cancellation_fallbacks"] == 31


def test_divergence_is_reported_without_clipping():
    W, b, lam, B = state()
    with pytest.warns(RuntimeWarning, match="stability"):
        with pytest.raises(SGDStabilityError, match="step") as caught:
            solve_minibatch_sgd(W, b, lam, B, SGDConfig(learning_rate=10., steps=50, batch_size=1))
    assert 1 <= caught.value.step <= 50


@pytest.mark.parametrize("values", [dict(learning_rate=0), dict(learning_rate=float("nan")),
    dict(batch_size=0), dict(batch_size=1.5), dict(steps=True), dict(steps=0),
    dict(seed=-1), dict(noise_std=-.1), dict(noise_std=float("inf")),
    dict(noise_std=1e300), dict(save_every=0)])
def test_invalid_sgd_settings(values):
    with pytest.raises(ValueError):
        SGDConfig(**values)
