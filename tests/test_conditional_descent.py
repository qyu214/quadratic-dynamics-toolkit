from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest

from src.conditional_descent import conditional_coefficients, descent_bounds
from src.optimizers import Optimizer, OptimizerConfig
from src.risk import population_risk
from src.sgd import batch_loss_and_gradients


@pytest.mark.parametrize("width,teacher,noise", [
    (1, [1., 0.], 0.),
    (2, [.96, .7], .18),
])
def test_full_conditional_polynomial_against_gauss_hermite_and_actual_update(width, teacher, noise):
    # The realized quartic coefficient has degree <= 16 in each input and <= 4
    # in scalar observation noise. Nine and three Gaussian nodes are sufficient.
    lam = np.array([1., .4])
    teacher = np.asarray(teacher)
    W = np.array([[.3, -.4], [.7, .2]])[:, :width]
    bias, delta, rate = -.32, .07, .039
    root = np.diag(np.sqrt(lam))
    M = root @ W @ W.T @ root / width
    A = M - np.diag(lam*teacher)
    e = bias - np.trace(M)
    initial, _ = population_risk(W, bias, lam, teacher)
    c = conditional_coefficients(W, bias, lam, teacher, delta=delta, noise_std=noise)
    nodes, weights = np.polynomial.hermite.hermgauss(9)
    noise_nodes, noise_weights = np.polynomial.hermite.hermgauss(3)
    expected = np.zeros(4)
    new_risk = 0.
    settings = OptimizerConfig(algorithm="sgd", lr=rate, bias_lr=rate/delta)
    for i, j, k in product(range(9), range(9), range(3)):
        probability = weights[i]*weights[j]*noise_weights[k]/np.pi**1.5
        x = np.sqrt(2*lam)*nodes[[i, j]]
        y = (x*x)@teacher - lam@teacher + noise*np.sqrt(2)*noise_nodes[k]
        _, gradient, bias_gradient = batch_loss_and_gradients(W, bias, x[None, :], np.array([y]))
        C = root @ (W@gradient.T + gradient@W.T) @ root / width
        K = root @ gradient @ gradient.T @ root / width
        mismatch_linear = np.trace(C) - bias_gradient/delta
        mismatch_quadratic = -np.trace(K)
        expected += probability*np.array([
            -2*np.sum(A*C) + e*mismatch_linear,
            np.sum(C*C) + 2*np.sum(A*K) + e*mismatch_quadratic + mismatch_linear**2/2,
            -2*np.sum(C*K) + mismatch_linear*mismatch_quadratic,
            np.sum(K*K) + mismatch_quadratic**2/2,
        ])
        new_W = W.copy()
        new_b = Optimizer(settings, W.shape).step(new_W, bias, gradient, bias_gradient)
        new_risk += probability*population_risk(new_W, new_b, lam, teacher)[0]
    assert_allclose(c, expected, rtol=2e-13, atol=2e-13)
    assert_allclose(initial + c @ (rate**np.arange(1, 5)), new_risk, rtol=4e-14)


def test_frozen_zero_student_has_known_one_step_boundary():
    W = np.zeros((4, 3))
    b, delta, noise = .3, .05, .2
    lam = np.array([1., .6, .45, .38])
    teacher = np.array([.8, .5, 0., 0.])
    second = b*b + 2*np.sum((lam*teacher)**2) + noise**2
    c = conditional_coefficients(W, b, lam, np.diag(teacher), delta=delta, noise_std=noise)
    assert_allclose(c, [-b*b/delta, second/(2*delta**2), 0., 0.], rtol=2e-15)
    assert_allclose(descent_bounds(c), [2*delta*b*b/second]*2, rtol=2e-15)
    balanced = conditional_coefficients(W, 0., lam, teacher, delta=delta, noise_std=noise)
    assert descent_bounds(balanced) == (0., 0.)


@pytest.mark.parametrize("quartic,first", [
    ([-3, 7, -5, 1], 1.),              # first (double) zero of (x-1)^2(x-3)
    ([-1, 6, -11, 6], 1/3),            # three separate positive roots
    ([0, -1, 2, 0], .5),               # leading zero, genuinely quadratic onset
    ([0, 0, 0, 0], 0.), ([0, 1, 0, 2], 0.),
    ([-1, -1, -1, 0], np.inf), ([-1, 1, -1, 0], np.inf),
])
def test_first_connected_strict_interval_and_sufficient_bound(quartic, first):
    boundary, safe = descent_bounds(quartic)
    assert_allclose(boundary, first, rtol=3e-15)
    assert safe <= boundary
    if 0 < safe < np.inf:
        rate = safe*(1-1e-6)
        assert np.polynomial.polynomial.polyval(rate, quartic) < 0


@pytest.mark.parametrize("params", [{"delta": 0.}, {"noise_std": -.1}, {"noise_std": np.nan}])
def test_invalid_conventions(params):
    with pytest.raises(ValueError):
        conditional_coefficients(np.ones((2, 1)), .2, [1., .7], [1., 0.], **params)
