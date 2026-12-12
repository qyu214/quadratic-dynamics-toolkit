from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from src.comparison import comparison_figure, read_result_csv, summarize_results
from src.experiment_config import ExperimentConfig
from src.experiments import run_experiment, simulate_experiment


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


@pytest.mark.parametrize("study_id", ["NA", "null", "001"])
def test_csv_roundtrip_preserves_text_identifiers_and_undefined_uncertainty(tmp_path, study_id):
    experiment = ExperimentConfig.from_dict({
        "study_id": study_id,
        "base": {"d": 6, "r": 3, "rs": 2, "time_max": .4, "n_time_points": 5, "replicates": 1},
        "conditions": [{"label": "001", "beta": 0.1},
                       {"label": "NA", "beta": 0.3},
                       {"label": "null", "beta": 0.5}],
    })
    expected = simulate_experiment(experiment)
    path = run_experiment(experiment, tmp_path / "run")
    actual = read_result_csv(path / "trajectories.csv")
    summary = read_result_csv(path / "summary.csv")
    endpoints = read_result_csv(path / "endpoints.csv")
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    expected_summary, expected_endpoints = summarize_results(expected)
    pd.testing.assert_frame_equal(summary, expected_summary, check_exact=True)
    pd.testing.assert_frame_equal(endpoints, expected_endpoints, check_exact=True)
    assert list(endpoints.label) == ["001", "NA", "null"]
    assert summary.study_id.eq(study_id).all()
    assert summary[["sd_risk", "mcse_risk", "ci95_low", "ci95_high"]].isna().all().all()
    fig = comparison_figure(summary, show_floors=False, show_intervals=False)
    assert [line.get_label() for line in fig.axes[0].lines] == ["001", "NA", "null"]
    fig.clear()
