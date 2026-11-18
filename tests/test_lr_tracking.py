import numpy as np
import pytest

from scripts.lr_tracking import gf_clock, observation_steps
from src.dgps import make_diagonal_spectrum
from src.methods import population_risk_and_gradients
from src.methods_optimized import low_rank_field


def test_gf_clock_matches_both_paper_mean_increments():
    W = np.random.default_rng(719).standard_normal((8, 3))
    lam, B = make_diagonal_spectrum(8, .6, .1, 4)
    b, delta, eta = -.6, .05, .002
    _, grad_W, grad_b, _ = population_risk_and_gradients(W, b, lam, np.diag(B))
    field_W, mismatch = low_rank_field(W, b, lam, lam**2 * B)
    t, solver_delta = gf_clock([0, eta], delta, W.shape[1])
    np.testing.assert_allclose(t[1]*field_W, -eta*grad_W, rtol=1e-14)
    np.testing.assert_allclose(-t[1]*mismatch/solver_delta, -eta*grad_b/delta, rtol=1e-14)


def test_observation_steps_require_exact_observations():
    np.testing.assert_array_equal(observation_steps(np.array([0., .25]), .03125), [0, 8])
    with pytest.raises(ValueError, match="coincide"):
        observation_steps(np.array([0., .25]), .03)
