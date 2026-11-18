from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind

from scripts.report_centered_sgd import contrast, initial_gradient_moments, welch_interval


@pytest.mark.parametrize("noise", [0., .4])
def test_euclidean_gradient_noise_at_a_fixed_state(noise):
    W = np.array([[.4, -.2], [.3, .6]])
    lam, teacher = np.array([1., .3]), np.array([.9, .4])
    z, weights = np.polynomial.hermite_e.hermegauss(5)
    weights /= np.sqrt(2*np.pi)
    mean = np.zeros_like(W)
    centered = oracle = 0.
    D = W @ W.T/W.shape[1] - np.diag(teacher)
    for i, j, k in product(range(5), repeat=3):
        x = np.sqrt(lam)*z[[i,j]]
        p = weights[i]*weights[j]*weights[k]
        q = x @ D @ x - np.dot(lam, D.diagonal()) - noise*z[k]
        g = (2/W.shape[1])*q*np.outer(x, x @ W)
        gc = g-(2/W.shape[1])*q*(lam[:, None]*W)
        oracle += p*np.sum(g*g)
        centered += p*np.sum(gc*gc)
        mean += p*gc
    values = initial_gradient_moments(W, lam, teacher, noise)
    signal = np.sum(mean*mean)
    np.testing.assert_allclose([values[k] for k in ["oracle_second", "centered_second", "signal_squared",
                                                    "oracle_variance", "centered_variance"]],
                               [oracle, centered, signal, oracle-signal, centered-signal], rtol=3e-14)


def test_contrasts_preserve_failures_pairing_and_independent_variability():
    group = pd.DataFrame(dict(replicate=[0,1,2], initial_weight_sha256=["a","b","c"],
                              noise_seed_sequence=["q","r","s"], data_seed_sequence=["x","y","z"],
                              complete=True, feature_success=[True]*3, feature_terminal_risk=[2.,4.,8.]))
    other = group.copy()
    other.feature_terminal_risk += 1.
    result = contrast(group, other, paired=True)
    np.testing.assert_allclose([result["risk_low"], result["risk_high"]], [-1., -1.])
    other.loc[0, ["complete", "feature_success", "feature_terminal_risk"]] = [False, False, np.nan]
    result = contrast(group, other, paired=True)
    assert np.isnan(result["mean_final_F_diff"]) and result["success_diff"] == pytest.approx(1/3)
    other.loc[0, "data_seed_sequence"] = "different"
    with pytest.raises(ValueError, match="unmatched"):
        contrast(group, other, paired=True)
    x, y = np.array([1.,2.,3.]), np.array([3.,5.,10.])
    result = welch_interval(x, y)
    ci = ttest_ind(x, y, equal_var=False).confidence_interval()
    np.testing.assert_allclose(result, [x.mean()-y.mean(), ci.low, ci.high])
