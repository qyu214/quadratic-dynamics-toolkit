"""Closed-form trajectories in toolkit time, independent of either ODE backend."""
import numpy as np
import pytest

from src.dgps import make_diagonal_spectrum
from src.optimizer_gf import plan_reference, solve_reference


@pytest.mark.parametrize("i", [1, 3])  # a nonzero teacher mode and a null teacher mode
def test_centered_single_active_eigenspace(i):
    lam, teacher = make_diagonal_spectrum(5, 0.6, 0.1, teacher_rank=3)
    W = np.zeros((5, 3))
    W[i] = [0.2, -0.5, 0.7]
    times = np.array([0.0, 0.13, 0.9, 2.0])
    observed = solve_reference(W, None, lam, teacher, times, bias_speed=None,
                               evaluator="auto", rtol=1e-12, atol=1e-14)

    # a = ||W[i,:]||² / rs satisfies a' = 8 λ_i² a (teacher_i - a).
    a0 = W[i] @ W[i] / W.shape[1]
    h = teacher[i]
    if h > 0:
        a = h / (1 + (h / a0 - 1) * np.exp(-8 * lam[i]**2 * h * times))
    else:
        a = a0 / (1 + 8 * lam[i]**2 * a0 * times)
    other = np.arange(len(lam)) != i
    expected = np.sum((lam[other]*teacher[other])**2) + (lam[i]*(a-h))**2
    np.testing.assert_allclose(observed["feature_risk"], expected, rtol=0, atol=4e-11)
    np.testing.assert_array_equal(observed["population_risk"], observed["feature_risk"])
    np.testing.assert_array_equal(observed["bias_mismatch"], np.zeros_like(times))


@pytest.mark.parametrize("gamma", [0.0, 0.07])
def test_joint_bias_decay_in_sgd_update_units(gamma):
    lam, teacher = make_diagonal_spectrum(5, 0.6, 0.1, teacher_rank=3)
    W = np.zeros((5, 3))
    b = -0.8
    eta, rs = 3 / 128, W.shape[1]
    steps = np.array([0, 1, 7, 23])
    entry = dict(algorithm="sgd", centering_mode="trainable_bias", lr=eta,
                 bias_lr=gamma, bias_rule="sgd", weight_decay=0.)
    clock, times, speed = plan_reference(entry, rs, steps, {})
    assert clock == "sgd_time"
    np.testing.assert_array_equal(times, steps * eta / rs)
    observed = solve_reference(W, b, lam, teacher, times, bias_speed=speed,
                               evaluator="auto", rtol=1e-12, atol=1e-14)
    # W stays zero. With the matched clock, e(t_k) = b0 exp(-k * gamma).
    e = b * np.exp(-steps * gamma)
    np.testing.assert_allclose(observed["bias_mismatch"], e, rtol=0, atol=8e-11)
    np.testing.assert_allclose(observed["population_risk"],
                               np.sum((lam*teacher)**2) + e**2/2, rtol=0, atol=8e-11)
