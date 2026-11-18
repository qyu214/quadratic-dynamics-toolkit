"""Independent dynamics, noise and dimension checks for the population-centered model."""
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from src.centered_sgd import centered_batch_loss_and_gradient, centered_population_gf_rhs
from src.methods import population_risk_and_gradients


@pytest.mark.parametrize("clock, multiplier", [("raw", 1), ("toolkit", 2)])
def test_aligned_gf_matches_analytic_logistic_and_zero_teacher_modes(clock, multiplier):
    lam = np.array([1.0, 0.63, 0.23])
    teacher = np.array([0.8, 0.5, 0.0])
    m = 2
    W = np.array([[0.6, 0.0], [0.0, 0.0], [0.0, -0.9]])
    times = np.array([0.0, 0.16, 0.7, 1.4])

    def vector_field(_, flat):
        return centered_population_gf_rhs(flat.reshape(W.shape), lam, teacher, time_scale=clock).ravel()

    sol = solve_ivp(vector_field, (0.0, times[-1]), W.ravel(), method="DOP853",
                    t_eval=times, rtol=2e-12, atol=1e-14)
    assert sol.success, sol.message
    expected = np.zeros((len(times), *W.shape))
    p0, p2 = W[0, 0]**2 / m, W[2, 1]**2 / m
    speed = multiplier * 8.0 / m
    signal = teacher[0] / (1.0 + (teacher[0] / p0 - 1.0)
                           * np.exp(-speed * lam[0]**2 * teacher[0] * times))
    tail = p2 / (1.0 + speed * lam[2]**2 * p2 * times)
    expected[:, 0, 0] = np.sqrt(m * signal)
    expected[:, 2, 1] = -np.sqrt(m * tail)
    assert_allclose(sol.y.T.reshape(expected.shape), expected, rtol=1e-11, atol=5e-14)


def test_balanced_joint_flow_has_same_instantaneous_matrix_direction_but_leaves_surface():
    W = np.array([[0.3, 0.7], [0.2, -0.1], [-0.5, 0.5]])
    lam = np.array([1.0, 0.5, 0.2])
    teacher = np.array([0.8, 0.5, 0.0])
    m = W.shape[1]
    v = np.dot(lam, np.diag(W @ W.T / m))
    _, joint_grad, joint_bias_grad, mismatch = population_risk_and_gradients(
        W, v, lam, np.diag(teacher))
    assert mismatch == joint_bias_grad == 0.0
    direction = centered_population_gf_rhs(W, lam, teacher, time_scale="toolkit")
    assert_allclose(direction, -m * joint_grad, atol=4e-15)
    trace_velocity = 2.0 / m * np.sum(lam[:, None] * W * direction)
    assert abs(trace_velocity) > 0.01


def normal_quadrature(n, dimension):
    nodes, weights = np.polynomial.hermite.hermgauss(n)
    for indices in product(range(n), repeat=dimension):
        yield np.sqrt(2.0) * nodes[list(indices)], np.prod(weights[list(indices)] / np.sqrt(np.pi))


def test_precision_metric_noise_difference_and_directional_variance_reversal():
    W = np.array([[0.31, 0.83], [-0.7, 0.36]])
    lam = np.array([1.0, 0.38])
    teacher = np.array([0.9, 0.3])
    noise = 0.17
    m = W.shape[1]
    D = np.sqrt(lam[:, None]) * W
    A = D @ D.T / m - np.diag(lam * teacher)
    kappa = 2.0 * np.sum(A * A) + noise**2
    # Choose a probe with <D,P>=1 and <A²D,P>=-kappa/8.
    pair = np.stack((D.ravel(), (A @ A @ D).ravel()))
    probe = np.linalg.lstsq(pair, [1.0, -kappa / 8.0], rcond=None)[0].reshape(W.shape)
    trace_difference = directional_difference = 0.0
    for draw, probability in normal_quadrature(5, 3):
        X = (np.sqrt(lam) * draw[:2])[None, :]
        y = (X**2) @ teacher - lam @ teacher + noise * draw[2]
        _, raw = centered_batch_loss_and_gradient(W, X, y, lam, estimator="oracle_raw")
        _, centered = centered_batch_loss_and_gradient(W, X, y, lam)
        raw = raw / np.sqrt(lam[:, None])
        centered = centered / np.sqrt(lam[:, None])
        trace_difference += probability * (np.sum(raw**2) - np.sum(centered**2))
        directional_difference += probability * (np.sum(raw * probe)**2 - np.sum(centered * probe)**2)
    h = 2.0 / m
    assert_allclose(trace_difference, h**2 * (kappa * np.sum(D**2) + 16.0 * np.sum((A @ D)**2)),
                    rtol=1e-12)
    assert_allclose(directional_difference, -h**2 * kappa, rtol=1e-12)


@pytest.mark.parametrize("estimator", ["centered", "oracle_raw"])
def test_zero_padded_gaussian_tail_has_exact_positive_one_step_risk_cost(estimator):
    W = np.array([[0.3, 0.6], [0.15, -0.4]])
    m = W.shape[1]
    lam = np.array([1.0, 0.8])
    teacher = np.array([0.9, 0.4])
    X = np.array([[0.4, -1.3]])
    eta = 0.11
    y = (X**2) @ teacher - lam @ teacher + 0.1
    q = (np.sum((X @ W)**2) - np.sum(lam[:, None] * W**2)) / m - y.item()
    a = (2.0 * eta * q / (m * np.sqrt(m))) * (X @ W).ravel()
    _, g = centered_batch_loss_and_gradient(W, X, y, lam, estimator=estimator)
    head = np.sqrt(lam[:, None] / m) * (W - eta * g)
    small_risk = np.sum((head @ head.T - np.diag(lam * teacher))**2)
    tail = np.array([0.45, 0.2])
    ext_lam = np.r_[lam, tail]
    ext_teacher = np.r_[teacher, np.zeros(len(tail))]
    extended = np.vstack((W, np.zeros((len(tail), m))))
    extra = 0.0
    for z, probability in normal_quadrature(3, len(tail)):
        full_X = np.r_[X.ravel(), np.sqrt(tail) * z][None, :]
        _, full_grad = centered_batch_loss_and_gradient(extended, full_X, y, ext_lam, estimator=estimator)
        updated = np.sqrt(ext_lam[:, None] / m) * (extended - eta * full_grad)
        assert_allclose(updated[:len(W)], head, atol=1e-15)
        actual = np.sum((updated @ updated.T - np.diag(ext_lam * ext_teacher))**2)
        extra += probability * (actual - small_risk)
    s2, s4 = np.sum(tail**2), np.sum(tail**4)
    predicted = 2 * s2 * np.sum((head @ a)**2) + (s2**2 + 2 * s4) * np.sum(a**2)**2
    assert predicted > 0.0
    assert_allclose(extra, predicted, rtol=1e-9, atol=3e-16)
