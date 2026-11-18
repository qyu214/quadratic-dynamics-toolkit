"""Independent prediction-space and symmetry checks of the conditional-rate proof."""
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from scripts.conditional_rate_pilot import spectral_certificate
from src.conditional_descent import conditional_coefficients, descent_bounds


def normal_rule(nodes, dimension):
    rule, weights = np.polynomial.hermite.hermgauss(nodes)
    indices = np.array(list(product(range(nodes), repeat=dimension)))
    return np.sqrt(2) * rule[indices], np.prod(weights[indices] / np.sqrt(np.pi), axis=1)


@pytest.mark.parametrize("m,delta,noise", [(1, .025, 0.), (3, .05, .17), (5, .2, .3)])
def test_conditional_coefficients_using_an_independent_gaussian_test_example(m, delta, noise):
    # Independent training and test Gaussians. Changing the predictor directly
    # avoids the analytic population risk, its gradients and cumulant evaluator.
    d = 2
    W = np.random.default_rng(1902).normal(size=(d, m))
    lam = np.array([1., .24])
    teacher = np.array([.83, .27])
    b = -.37
    train_z, px = normal_rule(9, d)
    test_z, pt = normal_rule(3, d)
    noises, pn = normal_rule(3, 1)
    test = test_z * np.sqrt(lam)
    test_proj = test @ W
    test_q = (test_proj**2).sum(axis=1)/m - b - (test**2) @ teacher + lam @ teacher
    expected = np.zeros(4)
    for x, p in zip(train_z * np.sqrt(lam), px):
        proj = x @ W
        q0 = proj @ proj/m - b - (x**2) @ teacher + lam @ teacher
        a_dot = test @ x
        for eps, p_noise in zip(noises[:, 0], pn):
            q = q0 - noise*eps
            # a and u are the eta and eta^2 terms of the new test residual.
            a = -q/delta - (4*q/m**2) * a_dot * (test_proj @ proj)
            u = (4*q*q/m**3) * a_dot**2 * (proj @ proj)
            terms = np.array([test_q*a, test_q*u+a*a/2, a*u, u*u/2])
            expected += p*p_noise*(terms @ pt)
    actual = conditional_coefficients(W, b, lam, teacher, delta=delta, noise_std=noise)
    assert_allclose(actual, expected, rtol=3e-13, atol=1e-12)


def test_duplicate_columns_preserve_law_at_matched_matrix_and_bias_updates():
    W = np.array([[.3, -.2], [.1, .6], [.1, -.3]])
    lam = np.array([1., .66, .4])
    teacher = np.array([.81, .4, .16])
    b, delta, k = .25, .06, 3
    duplicated = np.tile(W, (1, k))
    c = conditional_coefficients(W, b, lam, teacher, delta=delta)
    ck = conditional_coefficients(duplicated, b, lam, teacher, delta=k*delta)
    assert_allclose(c, ck*k**np.arange(1, 5), rtol=2e-13)
    assert_allclose(np.array(descent_bounds(ck)), k*np.array(descent_bounds(c)), rtol=2e-13)
    small = spectral_certificate(W, b, lam, teacher, delta=delta)
    large = spectral_certificate(duplicated, b, lam, teacher, delta=k*delta)
    assert_allclose(large, k*small, rtol=2e-13)


def test_rank_constrained_global_minimizer_can_have_positive_conditional_drift():
    lam = 2.**-np.arange(5)
    # U[0,0] and b are binary-exact, eliminating roundoff in the stationary slope.
    s1 = .75**2
    weighted_teacher = np.full(5, np.sqrt((1-s1*s1)/4))
    weighted_teacher[0] = s1
    assert_allclose(weighted_teacher @ weighted_teacher, 1.)
    W = np.zeros((5, 1))
    W[0, 0] = .75
    c = conditional_coefficients(W, s1, lam, weighted_teacher/lam, delta=.05)
    assert c[0] == 0 and c[1] > 0
    assert descent_bounds(c) == (0., 0.)
    rates = np.array([.001, .01131, .032, 1.])
    assert (np.polynomial.polynomial.polyval(rates, c) * rates > 0).all()
