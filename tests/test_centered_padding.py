"""Coupled-sample, spectral-moment and root checks for the controlled witnesses."""
from itertools import product

import numpy as np
import pytest
from scipy.special import roots_hermitenorm

from scripts.centered_spectral_witness import aligned_states, direct_quadrature, drift
from src.centered_drift import centered_coefficients
from src.centered_padding import controlled_model, head_conditional_injection
from src.centered_sgd import centered_batch_loss_and_gradient, centered_population_gf_rhs
from src.conditional_descent import descent_bounds
from src.risk import population_risk


@pytest.mark.parametrize("name", ["spread", "spike", "sqrt_spread", "sqrt_spike"])
def test_conditional_tail_injection_against_actual_updates(name):
    head, covariance, teacher = controlled_model("head")
    padded, lam, H = controlled_model(name)
    x = np.array([.65, -1.2])
    noise = .17
    y = np.array([x**2 @ teacher - covariance @ teacher + noise])
    _, head_g = centered_batch_loss_and_gradient(head, x[None], y, covariance)
    tail = lam[len(x):]
    coeff = head_conditional_injection(head, covariance, teacher, x, tail, noise=noise)
    nodes, weights = roots_hermitenorm(3)
    weights /= np.sqrt(2*np.pi)
    for eta in (.03, .15):
        head_next = head - eta*head_g
        head_risk = population_risk(head_next, None, covariance, teacher, evaluator="dense")[0]
        expected_gap = 0.
        for index in product(range(3), repeat=len(tail)):
            full_x = np.r_[x, np.sqrt(tail)*nodes[list(index)]]
            _, actual = centered_batch_loss_and_gradient(padded, full_x[None], y, lam)
            updated = padded - eta*actual
            np.testing.assert_allclose(updated[:2], head_next, atol=1e-16)
            if any(i != 1 for i in index):
                assert np.linalg.norm(updated[2:]) > 0
            full_risk = population_risk(updated, None, lam, H, evaluator="dense")[0]
            assert full_risk >= head_risk - 2e-16
            expected_gap += np.prod(weights[list(index)])*(full_risk - head_risk)
        np.testing.assert_allclose(expected_gap, drift(coeff, eta), rtol=1e-11, atol=4e-16)


def test_gf_embedded_subspace_is_invariant_away_from_initialization():
    W, lam, H = controlled_model("head")
    # Any head state lies on the invariant subspace; rotate it in parameter space.
    W = np.array([[.137, -.27], [.64, .11]])
    target = centered_population_gf_rhs(W, lam, H, time_scale="toolkit")
    for name in ("spread", "spike"):
        full, cov, teacher = controlled_model(name)
        full[:2] = W
        rhs = centered_population_gf_rhs(full, cov, teacher, time_scale="toolkit")
        np.testing.assert_allclose(rhs[:2], target, atol=2e-16)
        np.testing.assert_array_equal(rhs[2:], 0.)


def test_equal_first_two_trace_moments_do_not_identify_the_boundary():
    spread, spike = [controlled_model(k) for k in ("spread", "spike")]
    a, b = [s[1] for s in (spread, spike)]
    assert (a > 0).all() and (b > 0).all() and a.max() == b.max() == 1.
    np.testing.assert_array_equal(a[:2], b[:2])
    np.testing.assert_array_equal(spread[0], spike[0])
    np.testing.assert_array_equal(a*spread[2], b*spike[2])
    # The head and both tails use exact integer multiples of 1/100.
    a100, b100 = [np.rint(100*lam).astype(np.int64) for lam in (a,b)]
    assert sum(a100) == sum(b100) and a100@a100 == b100@b100
    assert sum(a100**4) < sum(b100**4)
    cs, ct = [centered_coefficients(*s) for s in (spread, spike)]
    np.testing.assert_allclose(cs[:3], ct[:3], rtol=5e-14)
    assert ct[3] > cs[3] > 0 and descent_bounds(ct)[0] < .03301 < descent_bounds(cs)[0]
    assert direct_quadrature(*spread, .03301) < -2.7e-5
    assert direct_quadrature(*spike, .03301) > 1.9e-5


def test_square_root_spectra_hold_the_entire_head_supported_quartic_fixed():
    a, b = [controlled_model(k) for k in ("sqrt_spread", "sqrt_spike")]
    for power in (2, 4):
        np.testing.assert_allclose(np.sum(a[1]**power), np.sum(b[1]**power), rtol=1e-15)
    assert abs(np.sum(a[1]) - np.sum(b[1])) > .1
    np.testing.assert_allclose(centered_coefficients(*a), centered_coefficients(*b), rtol=3e-13)


def test_aligned_activated_states_hold_all_spectral_moments_risk_and_gradient_energy_fixed():
    (_, a), (_, b) = aligned_states()
    np.testing.assert_array_equal(np.sort(a[1]), np.sort(b[1]))
    np.testing.assert_array_equal(a[1]*a[2], b[1]*b[2])
    Ua, Ub = [W*np.sqrt(lam[:,None]/W.shape[1]) for W, lam, H in (a, b)]
    np.testing.assert_allclose(Ua, Ub, rtol=4e-15)
    np.testing.assert_allclose(population_risk(a[0], None, a[1], a[2])[0],
                               population_risk(b[0], None, b[1], b[2])[0], rtol=4e-15)
    ca, cb = centered_coefficients(*a), centered_coefficients(*b)
    np.testing.assert_allclose(ca[0], cb[0], rtol=4e-15)
    assert min(ca[1:] - cb[1:]) > .1
    assert descent_bounds(ca)[0] < .0283 < descent_bounds(cb)[0]
    assert direct_quadrature(*a, .0283) > 2.6e-4
    assert direct_quadrature(*b, .0283) < -2.4e-4


def test_exact_gaussian_polynomials_certify_separated_first_boundaries():
    from fractions import Fraction

    pytest.importorskip("sympy")
    from scripts.centered_spectral_witness import rational_certificates

    states = {name: controlled_model(name) for name in ("spread", "spike")}
    states.update(aligned_states())
    signs = {"spread": -1, "spike": 1, "active_weak": 1, "active_strong": -1}
    for name, cert in rational_certificates(states).items():
        coefficients = [Fraction(c) for c in cert["coefficients"]]
        eta = Fraction(cert["eta"])
        value = sum(c*eta**i for i, c in enumerate(coefficients, start=1))
        assert value == Fraction(cert["drift"]) and signs[name]*value > 0
        # Descartes' rule yields exactly one positive zero for each reduced cubic.
        assert coefficients[0] < 0 < coefficients[-1]
        positive = [c > 0 for c in coefficients if c != 0]
        assert sum(a != b for a, b in zip(positive, positive[1:])) == 1
