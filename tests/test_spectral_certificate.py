import numpy as np
import pytest

from scripts.conditional_rate_pilot import DELTA, spectral_certificate
from src.conditional_descent import conditional_coefficients, descent_bounds
from src.dgps import make_diagonal_spectrum


@pytest.mark.parametrize("d,beta,noise", [(6, 0., 0.), (12, .6, .25), (24, 1., 0.)])
def test_explicit_spectral_certificate_delivers_claimed_drift(d, beta, noise):
    W = np.random.default_rng(907).normal(size=(d, 3)) / np.sqrt(d)
    lam, teacher = make_diagonal_spectrum(d, beta, .2, 4)
    c = conditional_coefficients(W, -.5, lam, teacher, delta=DELTA, noise_std=noise)
    eta = spectral_certificate(W, -.5, lam, teacher, delta=DELTA, noise_std=noise)
    endpoint, _ = descent_bounds(c)
    assert 0 < eta < endpoint
    for h in (eta, eta/2):
        drift_per_unit_rate = np.polynomial.polynomial.polyval(h, c)
        assert drift_per_unit_rate <= c[0]/4


def test_stationary_but_noisy_state_has_no_strict_descent_interval():
    lam, teacher = make_diagonal_spectrum(8, .6, .1, 4)
    W = np.zeros((8, 2))
    c = conditional_coefficients(W, 0., lam, teacher, delta=DELTA)
    np.testing.assert_allclose(c, [0., 1/DELTA**2, 0., 0.], atol=1e-13)
    assert spectral_certificate(W, 0., lam, teacher, delta=DELTA) == 0.
    assert descent_bounds(c) == (0., 0.)
