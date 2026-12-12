from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src import ui_support as ui
from src.comparison import comparison_figure, summarize_results
from src.experiment_config import ExperimentConfig
from src.experiments import simulate_experiment


def small_base():
    return {**ui.DEFAULTS, "d": 6, "r": 3, "rs": 2, "time_max": 0.4,
            "replicates": 2, "n_time_points": 5}


def test_editor_blank_inheritance_integer_conversion_and_separate_conditions():
    table = pd.DataFrame([{"label": "reference", "r": 3.0, "beta": np.nan},
                          {"label": "other", "r": 2.0, "initialization_std": "0.1"}, {}])
    cfg = ui.build_experiment(small_base(), "Custom comparison", table=table)
    assert len(cfg.conditions) == 2
    first, second = [c.config for c in cfg.conditions]
    assert first.r == 3 and first.beta == 0.35 and first.initialization_std == "paper"
    assert second.r == 2 and second.initialization_std == 0.1
    assert first.condition_id != second.condition_id
    assert first.rtol == second.rtol == 1e-8
    assert first.atol == second.atol == 1e-10


@pytest.mark.parametrize("parameter,values,expected", [
    ("alpha", "0.2, 0.4", [0.2, 0.4]), ("r", "1\n2.0", [1, 2]),
    ("initialization_std", "paper, 0.01", ["paper", 0.01]),
    ("bias_initialization", "normal, zero", ["normal", "zero"]),
])
def test_sweep_parsing(parameter, values, expected):
    cfg = ui.build_experiment(small_base(), "Single-parameter sweep", parameter=parameter, values=values)
    assert [getattr(c.config, parameter) for c in cfg.conditions] == expected


def test_large_integer_seed_is_not_rounded_through_float():
    assert ui.sweep_values("seed", "9007199254740993") == [9007199254740993]


@pytest.mark.parametrize("mode,options", [
    ("Custom comparison", {"table": pd.DataFrame()}),
    ("Custom comparison", {"table": pd.DataFrame([{"r": 2.5}])}),
    ("Custom comparison", {"table": pd.DataFrame([{"r": 7}])}),
    ("Custom comparison", {"table": pd.DataFrame([{"label": "a"}, {"label": "b"}])}),
    ("Single-parameter sweep", {"parameter": "r", "values": "1,2.5"}),
    ("Single-parameter sweep", {"parameter": "beta", "values": "0.2,,0.3"}),
    ("Single-parameter sweep", {"parameter": "beta", "values": "nan"}),
    ("Single-parameter sweep", {"parameter": "beta", "values": "-1"}),
    ("Single-parameter sweep", {"parameter": "rs", "values": "2,2"}),
])
def test_invalid_ui_specs_use_backend_validation(mode, options):
    with pytest.raises(ValueError):
        ui.build_experiment(small_base(), mode, **options)


def test_workload_warning_before_large_runs():
    small = ui.build_experiment(small_base(), "Single simulation")
    assert ui.workload(small) == (2, 10, [])
    large = ui.build_experiment({**small_base(), "d": 256, "replicates": 25}, "Single simulation")
    trajectories, rows, reasons = ui.workload(large)
    assert trajectories == 25 and rows == 125 and reasons
    many_workers = ui.build_experiment(small_base(), "Single simulation", workers=8)
    assert "many worker processes" in ui.workload(many_workers)[2]


@pytest.mark.parametrize("mode,options", [
    ("Single simulation", {}),
    ("Single-parameter sweep", {"parameter": "beta", "values": "0.1,0.5"}),
    ("Custom comparison", {"table": pd.DataFrame([{"label": "a", "r": 2}, {"label": "b", "r": 3}])}),
])
def test_ui_adapter_matches_backend_and_saves_replayable_bundle(tmp_path, mode, options):
    experiment = ui.build_experiment(small_base(), mode, **options)
    expected = simulate_experiment(experiment)
    run = ui.execute_experiment(experiment, tmp_path / "run")
    converters = {name: float for name in expected.select_dtypes("float").columns}
    actual = pd.read_csv(BytesIO(run.files["trajectories.csv"]), converters=converters)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    expected_summary, expected_endpoints = summarize_results(expected)
    pd.testing.assert_frame_equal(run.summary, expected_summary, check_exact=True)
    pd.testing.assert_frame_equal(run.endpoints, expected_endpoints, check_exact=True)
    assert ExperimentConfig.from_dict(run.config) == experiment
    assert run.metadata["status"] == "complete"
    assert run.metadata["workers"] == 1
    with ZipFile(BytesIO(run.archive())) as archive:
        assert set(archive.namelist()) == set(run.files)
        assert archive.read("resolved_config.json") == run.files["resolved_config.json"]
        assert archive.read("figures/learning_curves_linear.png").startswith(b"\x89PNG")


def plot_summary():
    rows = []
    for label, floor in [("a", 0.1), ("b", 0.3)]:
        for time, gap in [(0, 0.5), (1, 0.2), (2, 0.0), (3, -0.01), (4, 0.1)]:
            rows.append({"study_id": "test", "condition_id": label, "label": label, "rank_floor": floor,
                         "time": time, "mean_risk": floor + gap,
                         "ci95_low": floor + gap - 0.05, "ci95_high": floor + gap + 0.05})
    return pd.DataFrame(rows)


def test_gap_figure_subtracts_each_floor_and_shifts_intervals_without_mutation():
    summary = plot_summary()
    original = summary.copy(deep=True)
    fig = comparison_figure(summary, metric="gap")
    ax = fig.axes[0]
    for curve, floor_line in zip(ax.lines[::2], ax.lines[1::2]):
        np.testing.assert_allclose(curve.get_ydata(), [0.5, 0.2, 0, -0.01, 0.1], atol=1e-16, rtol=1e-14)
        np.testing.assert_array_equal(floor_line.get_ydata(), 0.0)
    # Both intervals are shifted to the same gap coordinates despite different floors.
    np.testing.assert_allclose(ax.collections[0].get_paths()[0].vertices,
                               ax.collections[1].get_paths()[0].vertices, atol=1e-16, rtol=1e-14)
    pd.testing.assert_frame_equal(summary, original, check_exact=True)
    fig.clear()


def test_log_gap_masks_zero_negative_and_zero_time_without_bridging():
    summary = plot_summary()
    fig = comparison_figure(summary, "loglog", metric="gap", show_intervals=False)
    assert len(fig.axes[0].lines) == 2  # Zero reference floors cannot appear on log axes.
    for line in fig.axes[0].lines:
        np.testing.assert_array_equal(np.isnan(line.get_ydata()), [True, False, True, True, False])
    fig.clear()
    summary["mean_risk"] = summary["rank_floor"]
    figure = comparison_figure(summary, "loglog", metric="gap")
    assert "No positive values" in figure.axes[0].texts[0].get_text()
    figure.savefig(BytesIO(), format="png")  # An all-zero gap is a valid render.
    figure.clear()


def test_plot_downloads_and_saved_loading_never_simulate(tmp_path, monkeypatch):
    run = ui.execute_experiment(ui.build_experiment(small_base(), "Single simulation"), tmp_path / "run")
    def forbidden(*args, **kwargs):
        raise AssertionError("No simulation expected")
    monkeypatch.setattr(ui, "run_experiment", forbidden)
    reopened = ui.load_run(run.path)
    pd.testing.assert_frame_equal(reopened.summary, run.summary)
    for scale in ("linear", "loglog"):
        for metric in ("risk", "gap"):
            files = ui.figure_downloads(run.summary, scale, metric)
            assert files["png"].startswith(b"\x89PNG")
            assert files["pdf"].startswith(b"%PDF")
    metadata = json.loads((run.path / "metadata.json").read_text())
    metadata["status"] = "failed"
    (run.path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incomplete or failed"):
        ui.load_run(run.path)


@pytest.mark.parametrize("study_id", ["NA", "null", "001"])
def test_csv_roundtrip_preserves_text_identifiers_and_undefined_uncertainty(tmp_path, study_id):
    experiment = ExperimentConfig.from_dict({
        "study_id": study_id,
        "base": {**small_base(), "replicates": 1},
        "conditions": [{"label": "001", "beta": 0.1},
                       {"label": "NA", "beta": 0.3},
                       {"label": "null", "beta": 0.5}],
    })
    expected = simulate_experiment(experiment)
    run = ui.execute_experiment(experiment, tmp_path / "run")
    actual = ui.read_result_csv(run.files["trajectories.csv"])
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    expected_summary, expected_endpoints = summarize_results(expected)
    pd.testing.assert_frame_equal(run.summary, expected_summary, check_exact=True)
    pd.testing.assert_frame_equal(run.endpoints, expected_endpoints, check_exact=True)
    assert list(run.endpoints.label) == ["001", "NA", "null"]
    assert run.summary.study_id.eq(study_id).all()
    assert run.summary[["sd_risk", "mcse_risk", "ci95_low", "ci95_high"]].isna().all().all()
    fig = comparison_figure(run.summary, show_floors=False, show_intervals=False)
    assert [line.get_label() for line in fig.axes[0].lines] == ["001", "NA", "null"]
    fig.clear()
