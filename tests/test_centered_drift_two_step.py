"""Quadrature of the cubic coefficient of two successive sample updates."""
from itertools import product

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
import pytest

from src.centered_drift import centered_coefficients
from src.centered_padding import controlled_model


def two_sample_cubic(lam, strength, width):
    # One active student column W[:, 0] = sqrt(width) * v. In these variables
    # the exact sample update is v' = v - eta * (2/width) q (xx.T-S) v.
    v = np.zeros(len(lam))
    v[0] = strength
    H = np.zeros(len(lam))
    H[0] = 1.
    # At the head-supported state the cubic eta coefficient has degree <=12
    # in each head input. In tail inputs the jth Taylor coefficient of v2,
    # j<=3, has degree <=j per draw, since the initial residual is head-only.
    quadratures = [hermegauss(7), *[hermegauss(3) for _ in lam[1:]]]
    rule = np.array(list(product(*[list(zip(nodes, weights/np.sqrt(2*np.pi)))
                                    for nodes, weights in quadratures])))
    X = rule[:, :, 0] * np.sqrt(lam)
    prob = rule[:, :, 1].prod(axis=1)
    y = (X**2) @ H - lam @ H
    Pv = X*(X@v)[:, None] - lam*v
    q = Pv@v - y
    h = 2./width
    first_steps = -h*q[:, None]*Pv

    def inner(left, S, right):
        return np.sum(left*S*right, axis=-1)

    s0 = inner(v, lam, v)
    target = lam**2*H
    expected = 0.
    for d1, weight in zip(first_steps, prob):
        # Expand the second actual sample update at v + eta*d1. Vj is the
        # coefficient of eta**j in the resulting v2 for each fresh example X.
        Pd = X*(X@d1)[:, None] - lam*d1
        q1 = 2*(Pv@d1)
        q2 = Pd@d1
        V1 = d1 - h*q[:, None]*Pv
        V2 = -h*(q[:, None]*Pd + q1[:, None]*Pv)
        V3 = -h*(q1[:, None]*Pd + q2[:, None]*Pv)
        s1 = 2*inner(v, lam, V1)
        s2 = 2*inner(v, lam, V2) + inner(V1, lam, V1)
        s3 = 2*inner(v, lam, V3) + 2*inner(V1, lam, V2)
        # F(v2)=(v2.T S v2)^2-2*v2.T S H S v2+constant.
        coeff = 2*s0*s3 + 2*s1*s2 - 4*(inner(v, target, V3) + inner(V1, target, V2))
        expected += weight * (prob @ coeff)
    return expected


@pytest.mark.parametrize("width", [1, 3])
def test_two_step_cubic_detects_third_tail_moment_with_equal_one_step_drift(width):
    tails = [controlled_model(name)[1][2:] for name in ("sqrt_spread", "sqrt_spike")]
    strength = .6
    one_step, two_step = [], []
    for tail in tails:
        lam = np.r_[1., tail]
        W = np.zeros((len(lam), width))
        W[0, 0] = np.sqrt(width)*strength
        H = np.r_[1., np.zeros(len(tail))]
        one_step.append(centered_coefficients(W, lam, H))
        two_step.append(two_sample_cubic(lam, strength, width))
    np.testing.assert_allclose(one_step[0], one_step[1], rtol=2e-13, atol=1e-13)
    delta_s3 = np.sum(tails[0]**3) - np.sum(tails[1]**3)
    # q=(strength^2-1)(z^2-1) and E[(z^2-1)^2 z^2]=10.
    head_moment = 10*(strength**2-1)**2 * width*strength**6
    difference = -64/width**4 * head_moment * delta_s3
    assert abs(difference) > 0.01
    np.testing.assert_allclose(two_step[0] - two_step[1], difference, rtol=5e-10, atol=1e-12)


def test_two_step_multiplier_for_full_head_with_observation_noise():
    W, lam, H = controlled_model("head")
    m = W.shape[1]
    sigma = .17
    U = np.sqrt(lam[:, None]/m)*W
    M = U@U.T
    A = M - np.diag(lam*H)
    C = U.T@U
    nodes, weights = hermegauss(5)  # q^2 ||C ell||^2 has input degree 6
    example = np.array(list(product(nodes, repeat=len(lam))))
    prob = np.array(list(product(weights/np.sqrt(2*np.pi), repeat=len(lam)))).prod(axis=1)
    X = example*np.sqrt(lam)
    ell = X@W
    residual = np.sum(ell**2, axis=1)/m - np.trace(C) - ((X**2)@H-lam@H)
    measured = prob @ ((residual**2+sigma**2)*np.sum((ell@C)**2, axis=1))
    M3 = M@M@M
    exact = m*((2*np.sum(A*A)+sigma**2)*np.trace(M3) + 8*np.trace(A@A@M3))
    np.testing.assert_allclose(measured, exact, rtol=2e-14)


def test_finite_rate_witness_inside_connected_descent_interval():
    from scripts.centered_two_step_witness import witness
    data = witness()
    assert data["eta"] == data["boundary"]/2
    assert data["expected_one_step_risk"] < data["initial_risk"]
    low = data["exact_degree_quadrature"]["expected_risk"]
    high = data["refined_quadrature"]["expected_risk"]
    assert 10 < low["first"] < low["second"] < 11
    assert -.023 < low["paired_difference"] < -.022
    np.testing.assert_allclose(list(low.values()), list(high.values()), rtol=2e-12, atol=1e-13)
