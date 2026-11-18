from itertools import product

import numpy as np
import pytest

from src.conditional_descent import conditional_coefficients
from src.optimizers import Optimizer, OptimizerConfig
from src.sgd import batch_loss_and_gradients
from src.sgd_component_drift import component_coefficients, frozen_window_weights


def components(W, b, lam, teacher):
    Y = np.sqrt(lam)[:, None]*W
    M = Y @ Y.T / W.shape[1]
    return np.array([np.sum((M-np.diag(lam*teacher))**2), (b-np.trace(M))**2/2])


@pytest.mark.parametrize("m,teacher,noise", [(1, [1., 0.], .11), (2, [.88, .4], 0.)])
def test_component_quartics_match_gaussian_integration_of_actual_sgd(m, teacher, noise):
    # Nine input nodes integrate every degree-16 component. Three noise nodes
    # integrate quartics in the independent scalar Gaussian observation noise.
    W = np.array([[-.4, .7], [.6, -.2]])[:, :m]
    b, delta = .31, .15
    lam, teacher = np.array([1., .36]), np.array(teacher)
    total = conditional_coefficients(W, b, lam, teacher, delta=delta, noise_std=noise)
    coeff = np.array(component_coefficients(W, b, lam, np.diag(teacher), delta=delta,
                                             noise_std=noise, total=total))
    np.testing.assert_allclose(coeff.sum(axis=0), total, rtol=3e-14, atol=2e-13)
    before = components(W, b, lam, teacher)
    nodes, weights = np.polynomial.hermite.hermgauss(9)
    nn, nw = np.polynomial.hermite.hermgauss(3)
    for eta in (.011, .047, .13, .18):
        settings = OptimizerConfig(algorithm="sgd", lr=eta, bias_lr=eta/delta)
        observed = np.zeros(2)
        for i,j,k in product(range(9), range(9), range(3)):
            x = np.sqrt(2*lam)*nodes[[i,j]]
            y = np.dot(x**2-lam, teacher) + noise*np.sqrt(2)*nn[k]
            _, grad, gb = batch_loss_and_gradients(W, b, x[None, :], np.array([y]))
            W1 = W.copy()
            b1 = Optimizer(settings, W.shape).step(W1,b,grad,gb)
            observed += (weights[i]*weights[j]*nw[k]/np.pi**1.5) * (components(W1, b1, lam, teacher)-before)
        np.testing.assert_allclose(coeff @ eta**np.arange(1, 5), observed, rtol=1e-12, atol=2e-14)


def test_zero_weight_bias_can_increase_while_features_are_stationary():
    W = np.zeros((3, 2))
    lam, teacher = np.array([1., .5, .25]), np.array([1., 0., 0.])
    f, b = component_coefficients(W, 0., lam, teacher, delta=.5)
    np.testing.assert_array_equal(f, np.zeros(4))
    np.testing.assert_allclose(b, [0., 4., 0., 0.])


@pytest.mark.parametrize("s", [1e-10, .08, .9, 1., 1.85, np.nextafter(2.,0.)])
def test_frozen_window_matches_exact_scalar_second_moment_recursion(s):
    risk_f, risk_b, noise_loss = .7, .4, .16
    a, b, c = frozen_window_weights(s, 1., window=64)
    next_bias = risk_b
    mean_risk = 0.
    for _ in range(64):
        next_bias = (1-s)**2*next_bias + s**2*(risk_f+noise_loss)
        mean_risk += (risk_f+next_bias)/64
    np.testing.assert_allclose(a*risk_f+b*risk_b+c*noise_loss, mean_risk, rtol=8e-15)
    if s == 1.:
        np.testing.assert_allclose([a, b, c], [2., 0., 1.])


def test_frozen_window_rejects_out_of_regime_rates():
    with pytest.raises(ValueError, match="eta/delta"):
        frozen_window_weights(.1,.05)
    with pytest.raises(ValueError, match="positive integer"):
        frozen_window_weights(.1, .2, window=True)
