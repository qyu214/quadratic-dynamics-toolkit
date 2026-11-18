import numpy as np
import pytest

from src.sgd_reliability import classify_path, reliable_boundary, summarize_rate


def path(risks, status="bounded_finite", horizon=8):
    return classify_path(np.arange(len(risks)), risks, status, horizon)


def test_rebounds_and_finite_excursions_have_separate_effects_on_progress():
    risks = [10, 9, 11, 12, 9, 7, 9, 8, 8.5]
    result = path(risks)
    assert [result[f"mean_q{i}"] for i in range(1, 5)] == [10, 10.5, 8, 8.25]
    assert result["up_steps"] == 4
    assert result["net_progress"] and result["sustained_down"] and result["success"]
    assert result["trend"] == "sustained_with_net_progress"
    risks[3] = 101
    result = path(risks, "exploding_finite")
    assert result["net_progress"] and result["sustained_down"]
    assert result["finite_excursion"] and result["first_excursion_step"] == 3
    assert result["complete"] and not result["success"]


@pytest.mark.parametrize("risks,trend", [
    ([1., 1, 1, 1, 1, 2, 1, 1, .9], "net_without_sustained_trend"),
    ([1., 1, 1, 1, .8, 2, 1, 1, 1], "temporary_dip"),
    ([1., 1, 1, 1, 1, .7, .8, .7, 1.2], "sustained_with_endpoint_rebound"),
    ([1.] * 9, "no_observed_progress"),
])
def test_distinguishes_endpoint_and_window_outcomes(risks, trend):
    result = path(risks)
    assert result["trend"] == trend and not result["success"]
    assert result["temporary_dip"] == (trend == "temporary_dip")
    assert result["endpoint_only_progress"] == (trend == "net_without_sustained_trend")


@pytest.mark.parametrize("status", ["nonfinite", "numerical_failure"])
def test_failure_preserves_prefix_excursion_without_imputing_terminal_progress(status):
    result = path([1., 10., 11., .5], status)
    assert result[status] and result["finite_excursion"]
    assert result["failure_step"] == 4 and result["first_excursion_step"] == 2
    assert result["mean_q1"] == 10.5 and result["mean_q2"] is None
    assert result["net_progress"] is None and result["sustained_down"] is None
    assert result["terminal_risk"] is None and not result["success"]


def test_initial_failure_and_uneven_quarters():
    result = path([], "nonfinite")
    assert result["failure_step"] == 0 and result["initial_risk"] is None
    uneven = path([9, 8, 6, 5, 4, 3], horizon=5)
    assert [uneven[f"mean_q{i}"] for i in range(1, 5)] == [7, 5, 4, 3]
    assert uneven["success"]


def test_large_finite_values_do_not_overflow_quarter_mean():
    with np.errstate(over="raise", invalid="raise"):
        result = path([1e308] * 9)
    assert result["mean_q1"] == 1e308 and not result["finite_excursion"]


@pytest.mark.parametrize("steps,risks,status,horizon", [
    ([0, 2], [1., 2.], "nonfinite", 8),
    ([0], [np.nan], "nonfinite", 8),
    ([0], [-1.], "nonfinite", 8),
    ([0], [1.], "bounded_finite", 8),
    ([0], [1.], "bad", 8),
    (range(5), [1.] * 5, "nonfinite", 4),
    ([0], [1.], "nonfinite", 3),
])
def test_rejects_malformed_prefix(steps, risks, status, horizon):
    with pytest.raises(ValueError):
        classify_path(steps, risks, status, horizon)


def test_joint_probability_keeps_failures_in_denominator_and_suppresses_survivor_means():
    success = path([5, 4, 4, 3, 3, 2, 2, 1, 1])
    failed = path([5, 51], "nonfinite")
    result = summarize_rate([success, failed])
    assert result["n_completed"] == result["successes"] == 1 and result["n"] == 2
    assert result["n_nonfinite"] == result["n_finite_excursion"] == 1
    assert result["n_net_progress"] == result["net_progress_denominator"] == 1
    assert result["success_fraction"] == .5
    assert np.isnan(result["mean_risk"]) and np.isnan(result["risk_low"])


def test_complete_excursion_included_in_terminal_mean():
    good = path([5, 4, 4, 3, 3, 2, 2, 1, 1])
    exc = path([5, 4, 4, 3, 3, 2, 2, 60, 9], "exploding_finite")
    result = summarize_rate([good, exc])
    assert result["n_completed"] == 2 and result["successes"] == 1
    assert result["mean_risk"] == 5.


def test_exact_bounds_and_target_decision_are_pointwise():
    yes = path([5, 4, 4, 3, 3, 2, 2, 1, 1])
    no = path([1.] * 9)
    result = summarize_rate([yes] * 16)
    assert result["success_lcb"] == pytest.approx(.05**(1/16))
    assert result["success_low"] == pytest.approx(.025**(1/16))
    assert result["success_ucb"] == result["success_high"] == 1.
    assert result["qualifies"] and result["rate_evidence"] == "supported"
    partial = summarize_rate([yes] * 12 + [no] * 4)
    assert partial["success_fraction"] >= partial["target"]
    assert not partial["qualifies"] and partial["rate_evidence"] == "inconclusive"
    low = summarize_rate([no] * 16)
    assert low["success_low"] == low["success_lcb"] == 0.
    assert low["success_ucb"] == pytest.approx(1.-.05**(1/16))
    assert low["rate_evidence"] == "below_target"


def test_irregular_boundary_and_gaps_are_explicit():
    result = reliable_boundary([.5, .2, .1, .3, .4], [False, False, True, True, True])
    assert result["qualifying_intervals"] == [[.1, .1], [.3, .4]]
    assert result["reentry"] and result["highest_qualifying"] == .4
    assert result["next_higher"] == .5 and result["status"] == "next_rate_unqualified"


@pytest.mark.parametrize("mask,highest,status", [
    ([False, False], None, "none_qualify"),
    ([False, True], 2., "upper_grid_limit"),
    ([True, True], 2., "upper_grid_limit"),
])
def test_grid_censoring(mask, highest, status):
    result = reliable_boundary([1., 2.], mask)
    assert result["status"] == status and result["highest_qualifying"] == highest
    assert result["next_higher"] is None and not result["reentry"]


def test_rejects_duplicate_rates_and_replicate_ids():
    yes = path([5, 4, 4, 3, 3, 2, 2, 1, 1])
    yes["replicate"] = 2
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_rate([yes, yes])
    with pytest.raises(ValueError, match="distinct"):
        reliable_boundary([1., 1.], [True, False])
