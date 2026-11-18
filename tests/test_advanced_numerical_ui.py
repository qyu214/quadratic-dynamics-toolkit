"""Numerical controls use the integrated backend only on an explicit run."""
from pathlib import Path
from unittest.mock import Mock
import json

import pandas as pd
import pytest

pytest.importorskip("streamlit", reason="Install requirements-ui.txt for the full UI suite")
from streamlit.testing.v1 import AppTest

from src import ui_support as ui
from src.experiments import simulate_experiment


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "RESULTS_DIR", tmp_path / "runs")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
                           default_timeout=30).run()
    for key, value in dict(d=8, r=6, rs=2, time_max=.4, replicates=1, n_time_points=5).items():
        app.number_input(key=key).set_value(value)
    app.run()
    assert not app.error and not app.exception
    return app


def test_defaults_are_unchanged(app):
    for key in ("method", "risk_evaluator", "state_storage"):
        assert app.selectbox(key=key).value == ui.DEFAULTS[key]
    for key in ("rtol", "atol"):
        assert app.number_input(key=key).value == ui.DEFAULTS[key]
    preview = app.dataframe[0].value
    for key in ("method", "risk_evaluator", "state_storage", "rtol", "atol"):
        assert preview[key].iloc[0] == ui.DEFAULTS[key]


@pytest.mark.parametrize("mode", ["Single simulation", "Single-parameter sweep", "Custom comparison", "Constrained sweep"])
def test_advanced_options_inherit_save_and_replay_in_every_mode(app, mode):
    app.radio(key="experiment_mode").set_value(mode).run()
    for key, value in dict(method="DOP853", risk_evaluator="blocked", state_storage="stream").items():
        app.selectbox(key=key).set_value(value)
    app.number_input(key="rtol").set_value(1e-9)
    app.number_input(key="atol").set_value(1e-11).run()
    assert not app.error and not app.exception
    app.button(key="run_simulation").click().run()
    assert not app.error and not app.exception
    run = app.session_state["completed_run"]
    for cfg in run.config["conditions"]:
        assert (cfg["method"], cfg["risk_evaluator"], cfg["state_storage"]) == ("DOP853", "blocked", "stream")
        assert cfg["rtol"] == 1e-9 and cfg["atol"] == 1e-11
    expected = simulate_experiment(run.config)
    converters = {name: float for name in expected.select_dtypes("float").columns}
    actual = pd.read_csv(run.path / "trajectories.csv", converters=converters)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    diag = pd.read_csv(run.path / "solver_diagnostics.csv")
    assert diag.method.eq("DOP853").all() and diag.retained_state_bytes.eq(0).all()
    assert diag.risk_evaluator.eq("blocked").all()
    assert json.loads(run.files["metadata.json"])["status"] == "complete"


def test_editing_all_controls_and_downloads_never_reexecutes(app, monkeypatch):
    execute = Mock(wraps=ui.execute_experiment)
    monkeypatch.setattr(ui, "execute_experiment", execute)
    app.selectbox(key="state_storage").set_value("stream").run()
    assert execute.call_count == 0
    app.button(key="run_simulation").click().run()
    saved = app.session_state["completed_run"]
    original = saved.files["trajectories.csv"]
    for key, value in dict(method="DOP853", risk_evaluator="dense", state_storage="retained").items():
        app.selectbox(key=key).set_value(value).run()
        assert execute.call_count == 1
    for key, value in dict(rtol=1e-9, atol=1e-11).items():
        app.number_input(key=key).set_value(value).run()
        assert execute.call_count == 1
    assert any("Current controls differ" in entry.value for entry in app.info)
    app.radio(key="plot_scale").set_value("Log-log").run()
    app.radio(key="plot_metric").set_value("Risk minus floor").run()
    app.checkbox(key="show_floors").uncheck().run()
    app.checkbox(key="show_intervals").uncheck().run()
    app.download_button(key="figure_png").click().run()
    app.selectbox(key="download_artifact").set_value("solver_diagnostics.csv").run()
    app.download_button(key="artifact_download").click().run()
    app.button(key="prepare_zip").click().run()
    assert execute.call_count == 1 and len(list(ui.RESULTS_DIR.glob("*"))) == 1
    assert app.session_state["completed_run"].files["trajectories.csv"] == original
    app.button(key="run_simulation").click().run()
    assert execute.call_count == 2 and len(list(ui.RESULTS_DIR.glob("*"))) == 2
    assert not app.error and not app.exception


@pytest.mark.parametrize("key,value", [("rtol", 0.), ("rtol", 1e-30), ("atol", 0.)])
def test_invalid_tolerances_disable_run_and_keep_previous_results(app, key, value):
    app.button(key="run_simulation").click().run()
    before = app.session_state["completed_run"].files["trajectories.csv"]
    app.number_input(key=key).set_value(value).run()
    assert app.error and not app.exception
    assert app.button(key="run_simulation").disabled
    assert app.session_state["completed_run"].files["trajectories.csv"] == before
    assert len(list(ui.RESULTS_DIR.glob("*"))) == 1


def test_lsoda_small_run_and_existing_large_state_guard(app):
    app.selectbox(key="method").set_value("LSODA").run()
    app.button(key="run_simulation").click().run()
    assert not app.error and not app.exception
    assert app.session_state["completed_run"].config["conditions"][0]["method"] == "LSODA"
    app.number_input(key="d").set_value(256)
    app.number_input(key="rs").set_value(32).run()
    assert app.error and "2048" in app.error[0].value
    assert app.button(key="run_simulation").disabled
