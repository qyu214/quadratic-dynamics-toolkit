"""The Explorer renders saved GF data, using separate clocks for SGD and other algorithms."""
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from src import optimizer_gf, optimizer_ui as ui


ENTRY = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def open_explorer():
    app = AppTest.from_file(ENTRY, default_timeout=30).run()
    return app.selectbox(key="workspace").set_value("Optimizer Explorer").run()


@pytest.fixture
def mixed_bundle(tmp_path):
    shared = dict(lr=.025, batch_size=2)
    entries = [
        dict(label="Joint SGD", algorithm="sgd", **shared),
        dict(label="Exact", algorithm="sgd", centering_mode="exact_centering", **shared),
        dict(label="Oracle", algorithm="sgd", centering_mode="oracle_recentered", **shared),
        dict(label="Momentum", algorithm="momentum", **shared),
        dict(label="Polar", algorithm="polar", centering_mode="exact_centering", **shared),
        dict(label="Muon", algorithm="muon", centering_mode="oracle_recentered", **shared),
    ]
    spec = {"model": {"d": 6, "r": 4, "rs": 2, "replicates": 3}, "budget": 6,
            "save_every": 2, "optimizers": entries,
            "gf_reference": {"enabled": True, "time_max": .2, "points": 5}}
    return ui.read_bundle(ui.backend.run_experiment(spec, tmp_path/"runs"/"mixed"))


@pytest.mark.parametrize("metric", ui.GF_METRICS)
def test_mixed_figure_preserves_independent_clocks_and_shared_flows(mixed_bundle, metric, monkeypatch):
    run = mixed_bundle
    monkeypatch.setattr(ui, "figure_png", lambda figure: figure)
    figure = ui.plot_results(run, metric, "samples", True, True, show_gf=True)
    upper, lower = figure.axes
    assert upper.get_xlabel() == "Fresh samples processed"
    assert "independent reference" in lower.get_xlabel()
    upper_refs = {line.get_label(): line for line in upper.lines if line.get_linestyle() == "--"}
    assert set(upper_refs) == {"Centered GF · Exact / Oracle", "Joint GF · Joint SGD"}
    lower_refs = {line.get_label(): line for line in lower.lines if line.get_linestyle() == "--"}
    assert set(lower_refs) == {"Centered GF · Polar / Muon", "Joint GF · Momentum"}
    paired = run["gf_summary"].loc[run["gf_summary"].label == "Exact"]
    independent = run["gf_summary"].loc[run["gf_summary"].label == "Muon"]
    np.testing.assert_array_equal(upper_refs["Centered GF · Exact / Oracle"].get_xdata(), [0, 4, 8, 12])
    np.testing.assert_array_equal(upper_refs["Centered GF · Exact / Oracle"].get_ydata(), paired[metric+"_mean"])
    np.testing.assert_allclose(lower_refs["Centered GF · Polar / Muon"].get_xdata(), np.linspace(0, .2, 5))
    np.testing.assert_array_equal(lower_refs["Centered GF · Polar / Muon"].get_ydata(), independent[metric+"_mean"])
    assert len(upper.collections) == 8 and len(lower.collections) == 2
    for panel in figure.axes:
        floor = next(line for line in panel.lines if line.get_label() == "Rank floor")
        np.testing.assert_array_equal(floor.get_ydata(), [0 if metric == "gap_to_floor" else run["floor"]]*2)


def test_replot_reopen_and_download_never_solve_again(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "RESULTS", tmp_path/"runs")
    runner = Mock(wraps=ui.backend.run_experiment)
    solver = Mock(wraps=optimizer_gf.solve_reference)
    monkeypatch.setattr(ui.backend, "run_experiment", runner)
    monkeypatch.setattr(optimizer_gf, "solve_reference", solver)
    app = open_explorer()
    app.checkbox(key="ox_compute_gf").check().run()
    app.number_input(key="ox_reps").set_value(2)
    app.number_input(key="ox_budget_steps").set_value(5)
    app.number_input(key="ox_save").set_value(2)
    app.number_input(key="ox_gf_rtol").set_value(5e-9).run()
    assert runner.call_count == solver.call_count == 0
    app.button(key="ox_run_button").click().run()
    assert not app.exception and not app.error
    saved = app.session_state["ox_run"]
    assert runner.call_count == 1 and solver.call_count == 2
    assert saved["config"]["gf_reference"]["rtol"] == 5e-9
    assert app.checkbox(key="ox_show_gf").value
    app.radio(key="ox_axis_steps").set_value("SGD GF time").run()
    for metric in ("Feature risk", "Risk minus floor"):
        app.selectbox(key="ox_metric").set_value(metric).run()
        assert not app.exception
    app.checkbox(key="ox_show_gf").uncheck().run()
    app.radio(key="ox_axis_steps").set_value("Samples processed").run()
    app.checkbox(key="ox_ci").uncheck().run()
    app.checkbox(key="ox_floor").uncheck().run()
    app.number_input(key="ox_gf_atol").set_value(1e-9).run()
    app.checkbox(key="ox_show_gf").check().run()
    app.download_button(key="ox_png").click().run()
    app.selectbox(key="ox_artifact").set_value("gf_summary.csv").run()
    app.button(key="ox_prepare").click().run()
    with ZipFile(BytesIO(app.session_state["ox_archive"])) as archive:
        assert set(archive.namelist()) == {*ui.BUNDLE_FILES, *ui.GF_FILES}
        assert archive.read("gf_trajectories.csv") == saved["files"]["gf_trajectories.csv"]
    assert not app.exception and not app.error
    reopened = open_explorer()
    reopened.button(key="ox_open").click().run()
    assert not reopened.exception and reopened.checkbox(key="ox_show_gf").value
    pd.testing.assert_frame_equal(reopened.session_state["ox_run"]["gf_summary"], saved["gf_summary"])
    assert runner.call_count == 1 and solver.call_count == 2


def test_missing_reference_artifact_preserves_access_to_optimizer(mixed_bundle):
    path = mixed_bundle["path"]
    (path/"gf_trajectories.csv").unlink()
    opened = ui.read_bundle(path)
    assert opened["gf_warning"] and "gf_trajectories.csv" in opened["gf_warning"]
    assert "gf_summary" not in opened
    pd.testing.assert_frame_equal(opened["summary"], mixed_bundle["summary"])


def test_two_batches_share_gf_updates_but_have_distinct_sample_coordinates(tmp_path, monkeypatch):
    spec = dict(model=dict(d=4, rs=2, replicates=2, centering_mode="exact_centering"), budget=3,
                save_every=2, gf_reference=dict(enabled=True), optimizers=[
                    dict(label="Online", algorithm="sgd", lr=.04, batch_size=1),
                    dict(label="Mini", algorithm="sgd", lr=.04, batch_size=8)])
    saved = ui.read_bundle(ui.backend.run_experiment(spec, tmp_path/"batches"))
    assert len(ui.gf_plot_groups(saved, "step")) == 1
    assert len(ui.gf_plot_groups(saved, "samples")) == 2
    monkeypatch.setattr(ui, "figure_png", lambda fig: fig)
    panel, = ui.plot_results(saved, "feature_risk", "gf_time", False, False, True).axes
    assert len(panel.lines) == 3 and "SGD GF time" in panel.get_xlabel()
    for line in panel.lines:
        np.testing.assert_allclose(line.get_xdata(), [0., .04, .06])


def test_mixed_bundle_reopens_with_a_visible_reference_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "RESULTS", tmp_path)
    spec = dict(model=dict(replicates=1), budget=2,
                optimizers=[dict(algorithm="sgd"), dict(algorithm="muon")],
                gf_reference=dict(enabled=True, max_internal_steps=1, time_max=1.))
    ui.backend.run_experiment(spec, tmp_path/"partial")
    monkeypatch.setattr(optimizer_gf, "solve_reference", lambda *a, **kw: pytest.fail("reopening ran a GF solve"))
    app = open_explorer()
    app.button(key="ox_open").click().run()
    assert not app.exception and not app.error
    assert any("Population GF failed" in warning.value for warning in app.warning)
    assert "SGD GF time" not in app.radio(key="ox_axis_steps").options
    assert any("RK45" in str(table.value.get("error")) for table in app.dataframe)
