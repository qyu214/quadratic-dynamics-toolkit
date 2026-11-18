"""Sample and population derivatives for a student with no trainable bias."""
from itertools import product

import numpy as np
import pytest

from src.centered_sgd import (balanced_bias, centered_batch_loss_and_gradient,
                              centered_population_gf_rhs, centered_population_risk_gradient,
                              centered_prediction)
from src.dgps import make_diagonal_spectrum
from src.sgd import batch_loss_and_gradients


def test_predictions_and_batch_derivative_include_trace_motion():
    rng = np.random.default_rng(216)
    W = rng.normal(size=(3, 2))
    X = rng.normal(size=(6, 3))
    y = rng.normal(size=len(X))
    lam = np.array([1., .37, .02])
    before = W.copy()

    # Evaluate predictions with a dense quadratic form and an independent trace.
    def predicted(weights):
        A = weights @ weights.T / weights.shape[1]
        return np.einsum("ni,ij,nj->n", X, A, X) - np.trace(np.diag(lam) @ A)

    def empirical_loss(weights):
        return .5 * np.mean((predicted(weights) - y)**2)

    np.testing.assert_allclose(centered_prediction(W, X, lam), predicted(W), atol=2e-15)
    loss, actual = centered_batch_loss_and_gradient(W, X, y, lam)
    oracle_loss, oracle = centered_batch_loss_and_gradient(W, X, y, lam, estimator="oracle_raw")
    frozen_loss, frozen_gradient, _ = batch_loss_and_gradients(W, balanced_bias(W, lam), X, y)
    assert oracle_loss == frozen_loss == loss
    assert loss == pytest.approx(empirical_loss(W), rel=1e-14)
    np.testing.assert_array_equal(oracle, frozen_gradient)
    np.testing.assert_allclose(oracle-actual, (2/W.shape[1]) * np.mean(predicted(W)-y)
                               * lam[:, None] * W, rtol=1e-14, atol=1e-15)
    assert np.linalg.norm(oracle-actual) > .01
    for ij in np.ndindex(W.shape):
        step = np.zeros_like(W)
        step[ij] = 2e-6
        derivative = (empirical_loss(W+step)-empirical_loss(W-step))/(2*step[ij])
        np.testing.assert_allclose(actual[ij], derivative, rtol=4e-8, atol=2e-9)
    np.testing.assert_array_equal(W, before)


@pytest.mark.parametrize("r, m", [(1, 4), (3, 2)])
@pytest.mark.parametrize("noise", [0., .4])
def test_quadrature_for_centered_and_oracle_updates(r, m, noise):
    # Degree four in Gaussian inputs and at most two in independent Gaussian noise.
    rng = np.random.default_rng(58)
    lam, teacher = make_diagonal_spectrum(3, .6, .1, r)
    W = rng.normal(0., .42, (3, m))
    nodes, weights = np.polynomial.hermite_e.hermegauss(3)
    weights /= np.sqrt(2*np.pi)
    total_loss, total_prediction = 0., 0.
    means = {mode: np.zeros_like(W) for mode in ("centered", "oracle_raw")}
    for indices in product(range(3), repeat=4):
        w = np.prod(weights[list(indices)])
        x = nodes[list(indices[:3])]*np.sqrt(lam)
        y = np.array([np.dot(x*x-lam, teacher) + noise*nodes[indices[3]]])
        total_prediction += w * centered_prediction(W, x[None], lam)[0]
        for mode, mean in means.items():
            loss, grad = centered_batch_loss_and_gradient(W, x[None], y, lam, estimator=mode)
            mean += w*grad
            if mode == "centered":
                total_loss += w*loss
    risk, population_gradient = centered_population_risk_gradient(W, lam, teacher)
    np.testing.assert_allclose(total_prediction, 0., atol=5e-16)
    np.testing.assert_allclose(total_loss, risk + .5*noise**2, rtol=4e-14, atol=5e-16)
    for mean in means.values():
        np.testing.assert_allclose(mean, population_gradient, rtol=5e-14, atol=3e-16)
    np.testing.assert_allclose(centered_population_gf_rhs(W, lam, teacher), -population_gradient,
                               rtol=5e-14, atol=3e-16)
    np.testing.assert_allclose(centered_population_gf_rhs(W, lam, teacher, time_scale="toolkit"),
                               -m*population_gradient, rtol=5e-14, atol=5e-16)


def test_population_objective_rank_floor_and_its_derivative():
    rng = np.random.default_rng(7)
    lam, teacher = make_diagonal_spectrum(5, .6, .1, 4)
    m = 2
    W = rng.normal(0., .3, (5, m))
    def independent_loss(weights):
        weighted = np.sqrt(lam[:, None])*weights
        A = weighted @ weighted.T/m - np.diag(lam*teacher)
        return np.linalg.norm(A)**2
    risk, gradient = centered_population_risk_gradient(W, lam, np.diag(teacher))
    assert risk == pytest.approx(independent_loss(W), rel=1e-14)
    for ij in np.ndindex(W.shape):
        step = np.zeros_like(W)
        step[ij] = 1e-6
        derivative = (independent_loss(W+step)-independent_loss(W-step))/(2*step[ij])
        assert gradient[ij] == pytest.approx(derivative, abs=3e-10)
    optimum = np.zeros_like(W)
    top = np.arange(m)
    optimum[top, top] = np.sqrt(m*teacher[:m])
    floor, stationary = centered_population_risk_gradient(optimum, lam, teacher)
    np.testing.assert_allclose(floor, np.sum((lam[m:]*teacher[m:])**2), rtol=5e-15)
    np.testing.assert_allclose(stationary, 0., atol=3e-15)


def test_exact_interpolator_has_zero_population_and_sample_motion():
    lam = np.array([1., .5, .25])
    W = np.array([[1., 0.], [0., .5], [0., 0.]])
    teacher = np.array([.5, .125, 0.])
    X = np.array([[1., 2., .25], [0., .5, 3.]])
    y = (X*X-lam) @ teacher
    risk, grad = centered_population_risk_gradient(W, lam, teacher)
    assert risk == 0.
    np.testing.assert_array_equal(grad, np.zeros_like(W))
    for mode in ("centered", "oracle_raw"):
        loss, grad = centered_batch_loss_and_gradient(W, X, y, lam, estimator=mode)
        assert loss == 0.
        np.testing.assert_array_equal(grad, np.zeros_like(W))


def test_shapes_and_method_names_are_explicit():
    W, lam = np.ones((2, 1)), np.ones(2)
    with pytest.raises(ValueError, match="covariance"):
        balanced_bias(W, lam[:1])
    with pytest.raises(ValueError, match="positive"):
        balanced_bias(W, [1., -.5])
    with pytest.raises(ValueError, match="batch matrix"):
        centered_prediction(W, np.ones((2, 3)), lam)
    with pytest.raises(ValueError, match="diagonal"):
        centered_population_risk_gradient(W, lam, np.ones((2, 2)))
    with pytest.raises(ValueError, match="estimator"):
        centered_batch_loss_and_gradient(W, W.T, np.zeros(1), lam, estimator="raw")
    with pytest.raises(ValueError, match="time_scale"):
        centered_population_gf_rhs(W, lam, lam, time_scale="unknown")
