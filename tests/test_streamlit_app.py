"""Exercise the real Streamlit script with AppTest and the small GF backend."""
from pathlib import Path
import json
from unittest.mock import Mock

import pandas as pd
import pytest

pytest.importorskip("streamlit", reason="Install requirements-ui.txt for Streamlit integration tests")
from streamlit.testing.v1 import AppTest

from src import ui_support as ui


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "RESULTS_DIR", tmp_path / "runs")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=20).run()
    at.number_input(key="d").set_value(6)
    at.number_input(key="r").set_value(3)
    at.number_input(key="rs").set_value(2)
    at.number_input(key="time_max").set_value(0.4)
    at.number_input(key="replicates").set_value(1)
    at.number_input(key="n_time_points").set_value(5)
    at.run()
    assert not at.exception and not at.error
    return at


@pytest.mark.parametrize("relation,constant,betas,alphas", [
    ("alpha+beta", 1., "0.75, 0, 0.25", [.25, 1., .75]),
    ("alpha+2*beta", 1., "0.375, 0, 0.125", [.25, 1., .75]),
])
def test_constrained_preview_run_and_replot(app, monkeypatch, relation, constant, betas, alphas):
    execute = Mock(wraps=ui.execute_experiment)
    monkeypatch.setattr(ui, "execute_experiment", execute)
    app.radio(key="experiment_mode").set_value("Constrained sweep").run()
    app.selectbox(key="constraint_relation").set_value(relation)
    app.number_input(key="constraint_c").set_value(constant)
    app.text_input(key="constraint_betas").set_value(betas).run()
    assert not app.error and not app.exception
    assert app.number_input(key="alpha").disabled and app.number_input(key="beta").disabled
    preview = app.dataframe[0].value
    assert list(preview.alpha) == alphas
    assert list(preview.beta) == [float(v) for v in betas.split(",")]
    assert execute.call_count == 0
    app.button(key="run_simulation").click().run()
    assert not app.error and not app.exception and execute.call_count == 1
    saved = app.session_state["completed_run"]
    assert json.loads(saved.files["config.json"])["constrained_sweep"]["relation"] == relation
    assert [c["alpha"] for c in saved.config["conditions"]] == alphas
    app.radio(key="plot_metric").set_value("Risk minus floor").run()
    app.radio(key="plot_scale").set_value("Log-log").run()
    app.number_input(key="constraint_c").set_value(1.5).run()
    assert execute.call_count == 1
    assert any("Current controls differ" in info.value for info in app.info)
    app.radio(key="experiment_mode").set_value("Single simulation").run()
    assert not app.number_input(key="alpha").disabled
    assert not app.exception


@pytest.mark.parametrize("values", ["0.2, 0.8", "-0.1", "nan", "0.1,,0.2", "0.1,0.1"])
def test_invalid_constrained_ui_disables_run(app, monkeypatch, values):
    execute = Mock(wraps=ui.execute_experiment)
    monkeypatch.setattr(ui, "execute_experiment", execute)
    app.radio(key="experiment_mode").set_value("Constrained sweep").run()
    app.text_input(key="constraint_betas").set_value(values).run()
    assert app.error and not app.exception
    assert app.button(key="run_simulation").disabled
    assert execute.call_count == 0
    assert not list(ui.RESULTS_DIR.glob("*"))


def test_only_run_button_executes_and_plot_edits_downloads_keep_results(app, monkeypatch):
    execute = Mock(wraps=ui.execute_experiment)
    monkeypatch.setattr(ui, "execute_experiment", execute)
    app.number_input(key="alpha").set_value(0.7).run()
    assert execute.call_count == 0 and not list(ui.RESULTS_DIR.glob("*"))
    app.button(key="run_simulation").click().run()
    assert execute.call_count == 1 and not app.exception and not app.error
    saved = app.session_state["completed_run"]
    before = saved.summary.copy(deep=True)
    assert saved.config["conditions"][0]["alpha"] == 0.7
    app.radio(key="plot_scale").set_value("Log-log").run()
    app.radio(key="plot_metric").set_value("Risk minus floor").run()
    app.checkbox(key="show_floors").uncheck().run()
    app.checkbox(key="show_intervals").uncheck().run()
    app.download_button(key="figure_png").click().run()
    app.selectbox(key="download_artifact").set_value("resolved_config.json").run()
    app.download_button(key="artifact_download").click().run()
    app.button(key="prepare_zip").click().run()
    assert app.session_state["archive_bytes"].startswith(b"PK")
    app.number_input(key="beta").set_value(0.6).run()
    assert any("Current controls differ" in info.value for info in app.info)
    assert execute.call_count == 1
    pd.testing.assert_frame_equal(app.session_state["completed_run"].summary, before, check_exact=True)
    assert len(list(ui.RESULTS_DIR.glob("*"))) == 1
    assert not app.exception and not app.error


def test_sweep_mode_with_custom_initialization_and_parallel_execution(app):
    app.radio(key="experiment_mode").set_value("Single-parameter sweep").run()
    app.selectbox(key="sweep_parameter").set_value("r")
    app.text_input(key="sweep_values").set_value("1, 3")
    app.selectbox(key="init_mode").set_value("Custom Gaussian std").run()
    app.number_input(key="init_std").set_value(0.1)
    app.selectbox(key="bias_init").set_value("zero")
    app.number_input(key="workers").set_value(2).run()
    app.button(key="run_simulation").click().run()
    assert not app.exception and not app.error
    saved = app.session_state["completed_run"]
    assert len(saved.config["conditions"]) == 2 and saved.metadata["workers"] == 2
    assert [c["r"] for c in saved.config["conditions"]] == [1, 3]
    assert all(c["initialization_std"] == 0.1 and c["bias_initialization"] == "zero"
               for c in saved.config["conditions"])
    assert saved.summary.groupby("condition_id").rank_floor.first().min() == 0


def test_comparison_editor_add_modify_remove_and_preserve_across_modes(app):
    app.radio(key="experiment_mode").set_value("Custom comparison").run()
    app.session_state["condition_editor"] = {
        "edited_rows": {"0": {"alpha": 0.8}},
        "added_rows": [{"label": "Added", "r": 1}],
        "deleted_rows": [1],
    }
    app.run()
    assert not app.exception and not app.error
    draft = app.session_state["comparison_draft"].copy(deep=True)
    assert list(draft.label) == ["Reference", "Lower teacher rank", "Added"]
    assert draft.iloc[0].alpha == 0.8
    app.radio(key="experiment_mode").set_value("Single simulation").run()
    app.radio(key="experiment_mode").set_value("Custom comparison").run()
    pd.testing.assert_frame_equal(app.session_state["comparison_draft"], draft)
    app.button(key="run_simulation").click().run()
    assert not app.exception and not app.error
    saved = app.session_state["completed_run"]
    assert [c["label"] for c in saved.config["conditions"]] == list(draft.label)
    assert saved.config["conditions"][0]["alpha"] == 0.8
    assert saved.metadata["trajectory_count"] == 3


def test_invalid_settings_and_failure_preserve_previous_result(app, monkeypatch):
    app.button(key="run_simulation").click().run()
    path = app.session_state["completed_run"].path
    app.number_input(key="r").set_value(7).run()
    assert app.button(key="run_simulation").disabled
    assert "r must be <= d" in app.error[0].value
    app.number_input(key="r").set_value(3).run()
    failing = Mock(side_effect=RuntimeError("intentional solver failure"))
    monkeypatch.setattr(ui, "execute_experiment", failing)
    app.button(key="run_simulation").click().run()
    assert not app.exception
    assert "intentional solver failure" in app.error[0].value
    assert app.session_state["completed_run"].path == path
    assert len(list(ui.RESULTS_DIR.glob("*"))) == 1


def test_cost_warning_requires_acknowledgment_for_current_settings(app):
    app.number_input(key="replicates").set_value(25).run()
    assert app.warning and app.button(key="run_simulation").disabled
    app.checkbox[0].check().run()
    assert not app.button(key="run_simulation").disabled
    app.number_input(key="seed").set_value(42).run()
    assert app.button(key="run_simulation").disabled
    assert not list(ui.RESULTS_DIR.glob("*"))


def test_explicit_grid_and_reopen_saved_run_without_solver(app, monkeypatch):
    app.selectbox(key="time_grid").set_value("explicit").run()
    app.text_area(key="explicit_times").set_value("0, 0.05, 0.4").run()
    app.button(key="run_simulation").click().run()
    assert not app.exception and not app.error
    saved = app.session_state["completed_run"]
    assert saved.config["conditions"][0]["times"] == [0, 0.05, 0.4]
    assert not any("Current controls differ" in info.value for info in app.info)
    forbidden = Mock(side_effect=AssertionError("Opening results must not run GF"))
    monkeypatch.setattr(ui, "execute_experiment", forbidden)
    fresh = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=20).run()
    fresh.button(key="open_results").click().run()
    assert not fresh.exception and not fresh.error and forbidden.call_count == 0
    pd.testing.assert_frame_equal(fresh.session_state["completed_run"].summary, saved.summary, check_exact=True)
