"""Independent checks of the centered SGD one-step coefficients in raw eta units."""
from math import comb, prod

import numpy as np
import pytest

from scripts.validate_centered_drift import (LAM_CHECK, TEACHER_CHECK, W_CHECK, gaussian_grid,
                                             quadrature_check, vectorized_observations)
from src.centered_drift import centered_coefficients
from src.conditional_descent import descent_bounds
from src.methods import loss_and_gradient


@pytest.mark.parametrize("W,lam,teacher,noise", [
    (W_CHECK, LAM_CHECK, TEACHER_CHECK, 0.),
    (W_CHECK, LAM_CHECK, TEACHER_CHECK, .17),
    (np.array([[.25], [.65]]), np.array([.125, 1.]), np.array([.2, .9]), 0.),
    (np.array([[.82]]), np.array([.375]), np.array([1.]), .2),
])
def test_cumulants_match_degree_exact_gaussian_quadrature_and_actual_updates(W, lam, teacher, noise):
    coeff = centered_coefficients(W, lam, teacher, noise_std=noise)
    analytic_grad = loss_and_gradient(W, lam, np.diag(teacher))[1]
    np.testing.assert_allclose(coeff[0], -np.sum(analytic_grad**2), rtol=3e-14)
    edge, sufficient = descent_bounds(coeff)
    assert 0 < sufficient <= edge < np.inf
    rates = np.array([.5, .99, 1.01, 1.25]) * edge
    oracle, direct = quadrature_check(W, lam, teacher, noise, rates)
    np.testing.assert_allclose(coeff, oracle, rtol=8e-13, atol=1e-15)
    np.testing.assert_allclose((rates[:, None]**np.arange(1,5)) @ coeff, direct, rtol=7e-12, atol=8e-15)
    assert np.all(direct[:2] < 0) and np.all(direct[2:] > 0)


@pytest.mark.parametrize("w,h", [(1., .875), (.5, 1.), (1., 1. + 2**-18)])
def test_scalar_underfit_overfit_and_near_interpolation(w, h):
    # For d=m=1, U=z²-1, c=2 lambda²(w²-h): w' = w(1 - eta*c*U²).
    lam = .5
    gap = w*w - h
    c = 2 * lam**2 * gap
    def central_chi_moment(n):
        return sum(comb(n, j)*(-1)**(n-j)*prod(range(1, 2*j, 2)) for j in range(n+1))
    factors = [-4*w*w*gap, (2*w*w*gap + 4*w**4), -4*w**4, w**4]
    expected = [lam**2 * factor * c**j * central_chi_moment(2*j) for j, factor in enumerate(factors, 1)]
    actual = centered_coefficients(np.array([[w]]), np.array([lam]), np.array([h]))
    np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=0)


def test_stationary_states_noise_and_zero_weight_matrix():
    lam, teacher = np.array([1., .25]), np.array([.5, .125])
    W = np.diag([1., .5])  # m=2 and WW.T/m exactly equals H.
    noiseless = centered_coefficients(W, lam, teacher)
    zero_weights = centered_coefficients(np.zeros_like(W), lam, teacher, noise_std=.15)
    np.testing.assert_array_equal(noiseless, np.zeros(4))
    np.testing.assert_array_equal(zero_weights, np.zeros(4))
    noisy = centered_coefficients(W, lam, teacher, noise_std=.125)
    np.testing.assert_array_equal(noisy[[0, 2]], np.zeros(2))
    assert noisy[1] > 0 and noisy[3] > 0
    assert descent_bounds(noiseless) == descent_bounds(noisy) == (0., 0.)
    oracle, direct = quadrature_check(W, lam, teacher, .125, [.01])
    np.testing.assert_allclose(noisy, oracle, rtol=7e-13, atol=1e-15)
    assert direct[0] > 0


def test_monte_carlo_vectorization_agrees_with_production_gradient_and_update():
    rates = [.004, .019]
    draws, mass = zip(*gaussian_grid([9, 9]))
    actual = np.asarray(mass) @ vectorized_observations(np.array(draws), rates)
    coeff, direct = quadrature_check(W_CHECK, LAM_CHECK, TEACHER_CHECK, 0., rates)
    np.testing.assert_allclose(actual, np.r_[coeff, direct], rtol=8e-13, atol=1e-15)
