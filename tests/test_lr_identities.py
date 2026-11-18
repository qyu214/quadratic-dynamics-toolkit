"""Check the research note's rate-scale and risk identities on a finite Gaussian model."""

from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest

from src.optimizers import Optimizer, OptimizerConfig
from src.risk import population_risk
from src.sgd import batch_loss_and_gradients


SPECTRUM = np.array([1., .3])
WEIGHTED_TEACHER = np.diag([.96, .28])  # Frobenius norm one.
TEACHER = np.diag(WEIGHTED_TEACHER) / SPECTRUM
SQRT_COV = np.diag(np.sqrt(SPECTRUM))
WEIGHTS = np.array([[.3, -.7], [.2, .6]])
BIAS = .25


def normal_quadrature(dimension):
    """Five nodes integrate all polynomials through degree nine per coordinate."""
    nodes, weights = np.polynomial.hermite.hermgauss(5)
    for indices in product(range(len(nodes)), repeat=dimension):
        index = list(indices)
        yield np.sqrt(2) * nodes[index], np.prod(weights[index]) / np.pi**(dimension / 2)


@pytest.mark.parametrize("variance", [1 / len(SPECTRUM), 1 / SPECTRUM.sum()])
def test_expected_initial_risk(variance):
    width = 2
    trace = SPECTRUM.sum()
    trace_squared_cov = SPECTRUM @ SPECTRUM
    matrix_risk = (np.linalg.norm(variance * np.diag(SPECTRUM) - WEIGHTED_TEACHER)**2
                   + variance**2 * (trace**2 + trace_squared_cov) / width)
    mean_square_mismatch = 1 + (variance * trace)**2 + 2 * variance**2 * trace_squared_cov / width
    measured = 0.
    for point, probability in normal_quadrature(5):
        W = np.sqrt(variance) * point[:-1].reshape(2, width)
        risk, _ = population_risk(W, point[-1], SPECTRUM, TEACHER)
        measured += probability * risk
    assert_allclose(measured, matrix_risk + mean_square_mismatch / 2, rtol=2e-14, atol=2e-15)


def test_gaussian_residual_weighted_moment():
    student = SQRT_COV @ WEIGHTS @ WEIGHTS.T @ SQRT_COV / WEIGHTS.shape[1]
    error = student - WEIGHTED_TEACHER
    mismatch = BIAS - np.trace(student)
    noise_std = .03
    moment = np.zeros((2, 2))
    for point, probability in normal_quadrature(3):
        z = point[:2]
        residual = z @ error @ z - np.trace(error) - mismatch - noise_std * point[-1]
        moment += probability * residual**2 * np.outer(z, z)
    residual_variance_term = 2 * np.linalg.norm(error)**2 + mismatch**2 + noise_std**2
    expected = residual_variance_term * np.eye(2) + 8 * error @ error - 4 * mismatch * error
    assert_allclose(moment, expected, rtol=2e-14, atol=2e-15)


def test_gaussian_batch_covariance_second_moment():
    batch = 2
    moment = np.zeros((2, 2))
    for point, probability in normal_quadrature(4):
        X = point.reshape(batch, 2) * np.sqrt(SPECTRUM)
        empirical = X.T @ X / batch
        moment += probability * empirical @ empirical
    expected = ((1 + 1 / batch) * np.diag(SPECTRUM**2)
                + SPECTRUM.sum() / batch * np.diag(SPECTRUM))
    assert_allclose(moment, expected, rtol=2e-14, atol=2e-15)


@pytest.mark.parametrize("rate", [.002, .019, .11])
def test_exact_one_step_risk_quartic(rate):
    width = WEIGHTS.shape[1]
    delta = .05
    X = np.array([[.8, .3], [-.2, 1.1], [1.2, -.7]])
    y = (X * X) @ TEACHER - SPECTRUM @ TEACHER
    _, direction, bias_gradient = batch_loss_and_gradients(WEIGHTS, BIAS, X, y)
    student = SQRT_COV @ WEIGHTS @ WEIGHTS.T @ SQRT_COV / width
    mismatch = BIAS - np.trace(student)
    first = SQRT_COV @ (WEIGHTS @ direction.T + direction @ WEIGHTS.T) @ SQRT_COV / width
    second = SQRT_COV @ direction @ direction.T @ SQRT_COV / width
    predicted_error = student - WEIGHTED_TEACHER - rate * first + rate**2 * second
    predicted_mismatch = mismatch + rate * (np.trace(first) - bias_gradient / delta) - rate**2 * np.trace(second)
    expected = np.linalg.norm(predicted_error)**2 + .5 * predicted_mismatch**2

    W = WEIGHTS.copy()
    optimizer = Optimizer(OptimizerConfig(algorithm="sgd", lr=rate, bias_lr=rate / delta), W.shape)
    b = optimizer.step(W, BIAS, direction, bias_gradient)
    measured, measured_mismatch = population_risk(W, b, SPECTRUM, TEACHER)
    assert_allclose([measured, measured_mismatch], [expected, predicted_mismatch], rtol=2e-14, atol=2e-15)
