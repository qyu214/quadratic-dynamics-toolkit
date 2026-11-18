import numpy as np
import pandas as pd
import pytest

from scripts import sgd_path_mechanism as study
from scripts.lr_pilot import explorer_spec, model
from scripts.reliable_rate_pilot import trajectory_runner
from src.experiment_config import SimulationConfig
from src.optimizer_experiments import validate


def reference_and_observed(rate, delta):
    settings = model(16, .6, "standard")
    cfg = SimulationConfig(**settings, seed=7201, replicates=2)
    entry = {"sample": rate}
    spec = explorer_spec(settings, 8, 1, entry, (7201, 7202), 2)
    spec["save_every"] = 1
    spec["optimizers"][0]["bias_lr"] = rate*(1/delta)
    resolved = validate(spec)
    expected = trajectory_runner(resolved)(resolved["optimizers"][0], 0)
    result = study.observe_path(cfg, 7202, rate, delta, 0, 8, (0, 4, 8), True)
    return expected, result


@pytest.mark.parametrize("rate,delta", [(.016, .05), (.016, .2), (1e40, .05)])
def test_recording_preserves_validated_paths_and_failure_prefix(rate, delta):
    (truth, original), (states, checkpoints, full, run) = reference_and_observed(rate, delta)
    for metric in ("step", "population_risk", "bias_mismatch"):
        np.testing.assert_array_equal([p[metric] for p in truth], [s[metric] for s in states])
    assert original["status"] == run["status"]
    assert original["initial_state_sha256"] == run["initial_state_sha256"]
    assert original["data_seed_sequence"] == run["data_seed_sequence"]
    assert [r["step"] for r in checkpoints] == [0, 4, 8]
    assert len(full) == 8
    assert sum(row["next_available"] for row in full) == len(states)-1
    assert full[-1]["next_available"] == run["complete"]
    assert checkpoints[-1]["next_planned"] is False
    if run["complete"]:
        assert all(row["drift_status"] == "ok" for row in checkpoints+full)
    else:
        assert run["failure_step"] == original["failure_step"]
        assert checkpoints[-1]["drift_status"] == "state_unavailable"


def test_energies_and_increment_alignment():
    _, (states, checkpoints, full, _) = reference_and_observed(.016, .05)
    for row in states:
        np.testing.assert_allclose(row["feature_risk"] + row["bias_risk"], row["population_risk"])
        assert row["bias_gradient_energy"] == pytest.approx(2*row["bias_risk"]/row["delta"])
        assert row["gradient_energy"] == row["weight_gradient_energy"] + row["bias_gradient_energy"]
    for item in full:
        step = item["step"]
        for term, metric in study.COMPONENTS.items():
            assert item[f"realized_{term}_drift"] == states[step+1][metric]-states[step][metric]
        assert item["conditional_total_drift"] == pytest.approx(
            item["conditional_feature_drift"] + item["conditional_bias_drift"])
    for item in checkpoints:
        assert item["total_c1"] == pytest.approx(-item["gradient_energy"])
        assert item["alternate_delta"] == .2
        assert item["alternate_total_drift"] == pytest.approx(item["alternate_bias_drift"] +
                                                               item["conditional_feature_drift"])
    assert "realized_total_drift" not in checkpoints[-1]


def test_observation_schedule_does_not_consume_a_training_draw():
    cfg = SimulationConfig(**model(16, .6, "standard"), seed=109)
    steps, _, _, _ = study.observe_path(cfg, 110, .011, .2, 1, 12, (0, 8), False)
    more, _, _, _ = study.observe_path(cfg, 110, .011, .2, 1, 12, (0, 1, 4, 8), True)
    assert steps == more


def test_paired_estimation_requires_complete_cohort_for_endpoints():
    rows = []
    for rep in range(3):
        for delta in study.DELTAS:
            end = 1. if delta == .05 else (.6 if rep else np.nan)
            rows.append(dict(lr=.016, delta=delta, replicate=rep, success=delta == .05,
                        finite_excursion=False, nonfinite=bool(np.isnan(end)),
                        terminal_risk=end, terminal_bias_risk=end, terminal_feature_risk=end,
                        average_feature_risk=end, average_bias_risk=end,
                        initial_state_sha256=str(rep), data_seed_sequence=str(rep),
                        noise_seed_sequence=str(rep)))
    runs = pd.DataFrame(rows)
    paired = study.paired_bias_effects(runs).set_index("metric")
    assert paired.loc["terminal_risk", "n_paired"] == 2
    assert np.isnan(paired.loc["terminal_risk", "slow_minus_fast"])
    assert paired.loc["success", "slow_minus_fast"] == -1.
    runs.loc[0, "data_seed_sequence"] = "mismatch"
    with pytest.raises(ValueError, match="Pairing mismatch"):
        study.paired_bias_effects(runs)


def test_aggregate_residual_observation_unit_is_replicate():
    rows = []
    for rep in range(3):
        for k in (0, 4):
            row = dict(lr=.016, delta=.05, replicate=rep, step=k, next_planned=True)
            for term in study.COMPONENTS:
                row.update({f"realized_{term}_drift": rep if k == 0 else rep+2,
                            f"conditional_{term}_drift": 1.})
            rows.append(row)
    summary = study.drift_agreement(pd.DataFrame(rows))
    avg = summary[(summary.step == "path_average") & (summary.component == "total")].iloc[0]
    assert avg.n_pairs == 3
    assert avg.mean_residual == pytest.approx(1.)


def test_bias_intervention_at_a_common_state_changes_only_immediate_bias_drift():
    _, (fast_path, fast_checks, _, _) = reference_and_observed(.016, .05)
    _, (slow_path, slow_checks, _, _) = reference_and_observed(.016, .2)
    fast, slow = fast_checks[0], slow_checks[0]
    assert fast["conditional_feature_drift"] == pytest.approx(slow["conditional_feature_drift"])
    assert fast["alternate_total_drift"] == slow["conditional_total_drift"]
    assert slow["alternate_bias_drift"] == pytest.approx(fast["conditional_bias_drift"])
    assert fast_path[1]["feature_risk"] == slow_path[1]["feature_risk"]
    assert fast_path[1]["bias_risk"] != slow_path[1]["bias_risk"]


def test_unrepresentable_diagnostic_does_not_stop_finite_sgd(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FloatingPointError("unrepresentable prediction")

    monkeypatch.setattr(study, "forecast", unavailable)
    (truth, _), (states, checkpoints, full, run) = reference_and_observed(.016, .05)
    assert run["complete"] and len(states) == len(truth)
    assert all(item["drift_status"] == "unrepresentable" for item in checkpoints + full)
    assert all(item["next_available"] for item in full)
