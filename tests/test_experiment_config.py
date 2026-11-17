import numpy as np
import pytest

from src.experiment_config import ExperimentConfig, SimulationConfig


@pytest.mark.parametrize("settings", [
    {"d": 0}, {"d": 3.5}, {"rs": True}, {"r": 0}, {"r": 33}, {"r": 2.5},
    {"alpha": -0.1}, {"beta": float("nan")}, {"time_max": float("inf")},
    {"replicates": 0}, {"seed": -1}, {"seed": 1.2}, {"delta": 0},
    {"rtol": 0}, {"atol": -1}, {"rtol": 1e-30}, {"max_step": 0},
    {"first_step": 41}, {"initialization_std": 0}, {"bias_initialization": "other"},
    {"time_grid": "other"}, {"n_time_points": 2}, {"time_start": 40},
    {"times": [0, 40]}, {"time_grid": "explicit"},
    {"time_grid": "explicit", "times": [1, 40]},
    {"time_grid": "explicit", "times": [0, 2, 1, 40]},
    {"time_grid": "explicit", "times": [0, 2]},
    {"time_grid": "explicit", "times": [0, float("nan"), 40]},
])
def test_reject_invalid_simulation_settings(settings):
    with pytest.raises(ValueError):
        SimulationConfig(**settings)


def test_time_grids_and_resolved_rank():
    linear = SimulationConfig(d=5, rs=7, time_grid="linear", time_max=2, n_time_points=3)
    assert linear.r == 5  # Widths greater than d are valid, too.
    np.testing.assert_array_equal(linear.build_times(), [0, 1, 2])
    log = SimulationConfig(time_start=0.1, time_max=10, n_time_points=4)
    np.testing.assert_allclose(log.build_times(), [0, 0.1, 1, 10], rtol=1e-15)
    explicit = SimulationConfig(time_grid="explicit", times=[0, 0.3, 2], time_max=2)
    np.testing.assert_array_equal(explicit.build_times(), [0, 0.3, 2])
    assert explicit.n_time_points == 3


def test_sweep_keeps_alpha_fixed_and_roundtrips():
    spec = {"study_id": "beta_sweep", "base": {"alpha": 0.8, "r": 6},
            "sweep": {"parameter": "beta", "values": [0.1, 0.35, 0.6]}}
    experiment = ExperimentConfig.from_dict(spec)
    assert [c.config.beta for c in experiment.conditions] == [0.1, 0.35, 0.6]
    assert all(c.config.alpha == 0.8 and c.config.r == 6 for c in experiment.conditions)
    assert ExperimentConfig.from_dict(experiment.to_dict()) == experiment
    assert "r" not in spec["base"] or spec["base"]["r"] == 6


def test_explicit_combinations_and_identity():
    base = {"d": 12, "r": 8, "replicates": 2}
    experiment = ExperimentConfig.from_dict({"base": base, "conditions": [
        {"label": "first", "alpha": 1, "beta": 0.1, "rs": 2},
        {"label": "second", "alpha": 0.2, "beta": 0.8, "d": 16, "r": 4, "rs": 6}]})
    first, second = [c.config for c in experiment.conditions]
    assert (first.d, first.r, first.alpha, first.beta, first.rs) == (12, 8, 1, 0.1, 2)
    assert (second.d, second.r, second.alpha, second.beta, second.rs) == (16, 4, 0.2, 0.8, 6)
    assert first.condition_id != second.condition_id
    assert first.condition_id.startswith("c_")
    assert SimulationConfig(alpha=1).condition_id == SimulationConfig(alpha=1.0).condition_id


@pytest.mark.parametrize("spec", [
    {"workers": 0}, {"study_id": "../bad"}, {"plot_scales": ["log"]},
    {"base": {"alphaa": 0.3}}, {"conditions": []}, {"conditions": [1]},
    {"conditions": [{}, {}]}, {"conditions": [{"label": ""}]},
    {"conditions": [{"label": "x"}, {"label": "x", "r": 4}]},
    {"conditions": [{}], "sweep": {}}, {"sweep": {"parameter": "r", "values": []}},
    {"sweep": {"parameter": "noncommuting", "values": [True]}},
    {"sweep": {"parameter": "r", "values": [3, 3]}}, {"unknown": 1},
])
def test_reject_invalid_experiments(spec):
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict(spec)
