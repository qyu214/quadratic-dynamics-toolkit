import numpy as np
from scipy.stats import beta

from scripts.reliable_boundary_check import BOUNDARY_SPLIT, N_RATES, RATES, simultaneous_summary
from scripts.reliable_rate_pilot import SPLITS, explorer_settings, study_plan


def test_followup_rates_and_new_seed_pairing_are_frozen():
    assert N_RATES == 4 and BOUNDARY_SPLIT[2] * N_RATES == 96
    assert RATES == {"isotropic16": [.016*np.sqrt(2), .032], "colored32": [.032, .032*np.sqrt(2)]}
    assert set(BOUNDARY_SPLIT[:2]).isdisjoint(root for split in SPLITS.values() for root in split[:2])
    for case, rates in RATES.items():
        cfg = explorer_settings(study_plan()["conditions"][case], rates, "boundary_check", split_settings=BOUNDARY_SPLIT)
        assert cfg["model"]["seed"] == 49111 and cfg["data_seed"] == 49112
        assert [row["lr"] for row in cfg["optimizers"]] == rates and cfg["model"]["replicates"] == 24


def test_simultaneous_intervals_use_four_two_sided_exact_intervals():
    k, n = 18, 24
    summary = simultaneous_summary(k,n)
    assert summary["interval_level"] == .9875
    tail = .05/(2*N_RATES)
    np.testing.assert_allclose([summary["simultaneous_low"],summary["simultaneous_high"]],
                               [beta.ppf(tail,k,n-k+1), beta.isf(tail,k+1,n-k)], atol=2e-12)
    assert summary["simultaneous_evidence"] == "inconclusive"
    assert simultaneous_summary(0,n)["simultaneous_evidence"] == "below_target"
    assert simultaneous_summary(n,n)["simultaneous_evidence"] == "supported"
