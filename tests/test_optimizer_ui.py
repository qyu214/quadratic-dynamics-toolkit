"""Exercise the optimizer UI entry point with real, small optimizer bundles."""
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from src import optimizer_ui as ui


SCRIPT = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def explorer():
    app = AppTest.from_file(SCRIPT, default_timeout=25).run()
    assert app.number_input(key="alpha").value == .35
    app.selectbox(key="workspace").set_value("Optimizer Explorer").run()
    assert not app.exception
    return app


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "RESULTS", tmp_path / "optimizers")
    monkeypatch.setattr(ui, "PILOT", tmp_path / "pilot")
    run = Mock(wraps=ui.backend.run_experiment)
    monkeypatch.setattr(ui.backend, "run_experiment", run)
    app = explorer()
    app.number_input(key="ox_budget_steps").set_value(4)
    app.number_input(key="ox_reps").set_value(2)
    app.number_input(key="ox_save").set_value(1).run()
    return app, run


def test_compare_replot_download_and_reopen(session):
    app, run = session
    app.radio(key="ox_mode").set_value("Compare optimizers").run()
    app.radio(key="ox_protocol").set_value("Fixed samples").run()
    app.number_input(key="ox_budget_samples").set_value(64)
    app.number_input(key="ox_sgd_batch_size").set_value(16)
    app.number_input(key="ox_momentum_momentum").set_value(.6)
    app.checkbox(key="ox_momentum_nesterov").uncheck().run()
    assert run.call_count == 0
    app.button(key="ox_run_button").click().run()
    assert not app.error and not app.exception, (app.error, app.exception)
    out = app.session_state["ox_run"]
    assert len(out["runs"]) == 8 and out["runs"].samples_planned.eq(64).all()
    assert out["runs"].groupby("replicate").initial_state_sha256.nunique().eq(1).all()
    opt = next(row for row in out["config"]["optimizers"] if row["algorithm"] == "momentum")
    assert not opt["nesterov"] and opt["momentum"] == .6
    steps = out["summary"].groupby("label").step.max()
    assert steps["SGD"] == 4 and steps["Exact polar"] == 2
    for metric in ("Risk minus floor", "Signed bias mismatch", "Elapsed seconds"):
        app.selectbox(key="ox_metric").set_value(metric).run()
    app.selectbox(key="ox_metric").set_value("Scalar bias").run()
    app.radio(key="ox_axis_samples").set_value("Optimizer steps").run()
    app.checkbox(key="ox_ci").uncheck().run()
    app.download_button(key="ox_png").click().run()
    app.number_input(key="ox_sgd_lr").set_value(.02).run()
    assert any("Current controls differ" in item.value for item in app.info)
    app.selectbox(key="ox_artifact").set_value("runs.csv").run()
    app.download_button(key="ox_file").click().run()
    app.button(key="ox_prepare").click().run()
    with ZipFile(BytesIO(app.session_state["ox_archive"])) as archive:
        assert set(archive.namelist()) == set(ui.BUNDLE_FILES)
        assert archive.read("trajectories.csv") == out["files"]["trajectories.csv"]
    assert not app.exception and run.call_count == 1
    app.selectbox(key="workspace").set_value("Population gradient flow").run()
    assert app.button(key="run_simulation") and not app.exception
    fresh = explorer()
    fresh.button(key="ox_open").click().run()
    pd.testing.assert_frame_equal(fresh.session_state["ox_run"]["summary"], out["summary"])
    assert not fresh.exception and run.call_count == 1


def test_sweep_validation_and_failure_retains_results(session):
    app, run = session
    app.radio(key="ox_mode").set_value("Parameter sweep").run()
    app.selectbox(key="ox_single").set_value("Polynomial Muon").run()
    app.selectbox(key="ox_sweep_field").set_value("ns_steps").run()
    app.text_input(key="ox_values_muon_ns_steps").set_value("1, 5").run()
    app.button(key="ox_run_button").click().run()
    assert not app.error and not app.exception
    saved = app.session_state["ox_run"]
    assert [row["ns_steps"] for row in saved["config"]["optimizers"]] == [1, 5]
    app.text_input(key="ox_values_muon_ns_steps").set_value("1, 1.5").run()
    assert app.button(key="ox_run_button").disabled and app.error
    app.selectbox(key="ox_sweep_field").set_value("lr").run()
    app.text_input(key="ox_values_muon_lr").set_value("0.01, 0.02").run()
    assert app.dataframe[0].value.lr.tolist() == [.01, .02]
    app.radio(key="ox_protocol").set_value("Fixed samples").run()
    app.number_input(key="ox_budget_samples").set_value(63).run()
    assert app.button(key="ox_run_button").disabled and "divisible" in app.error[0].value
    app.number_input(key="ox_budget_samples").set_value(64).run()
    run.side_effect = RuntimeError("simulated runner failure")
    app.button(key="ox_run_button").click().run()
    assert app.error and not app.exception
    assert app.session_state["ox_run"]["path"] == saved["path"] and run.call_count == 2


def test_failure_outcomes_visible_and_reference_settings(session):
    app, run = session
    app.number_input(key="ox_sgd_lr").set_value(1e35)
    app.number_input(key="ox_budget_steps").set_value(16).run()
    app.button(key="ox_run_button").click().run()
    assert not app.exception and not app.error
    out = app.session_state["ox_run"]
    assert out["runs"].status.eq("nonfinite").all()
    assert any("failure_step" in table.value for table in app.dataframe)
    assert out["summary"].iloc[-1].n_available == 0
    app.selectbox(key="ox_single").set_value("Polynomial Muon").run()
    app.selectbox(key="ox_muon_preset").set_value("PyTorch matrix + auxiliary Adam").run()
    assert app.selectbox(key="ox_muon_reference_precision").value == "torch_bf16"
    assert app.selectbox(key="ox_muon_reference_bias_rule").value == "adam"
    assert app.number_input(key="ox_muon_reference_weight_decay").value == .1
    assert run.call_count == 1


def test_open_pre_bias_bundle_and_preserve_literal_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "PILOT", tmp_path)
    monkeypatch.setattr(ui, "RESULTS", tmp_path / "optimizers")
    spec = {"model": {"replicates": 1}, "budget": 2,
            "optimizers": [{"algorithm": "sgd", "label": "NA"}, {"algorithm": "polar", "label": "003"}]}
    path = ui.backend.run_experiment(spec, tmp_path/"early-pilot")
    # The early pilot bundles predate the trained scalar bias column.
    # They still have signed mismatch, risk, the floor gap and clock measurements.
    df = pd.read_csv(path/"summary.csv", dtype={"label": str}, keep_default_na=False)
    df.drop(columns=["bias_mean", "bias_low", "bias_high"]).to_csv(path/"summary.csv", index=False)
    monkeypatch.setattr(ui.backend, "run_experiment", lambda *args: pytest.fail("Reopening called a solver"))
    app = explorer()
    app.button(key="ox_open").click().run()
    saved = app.session_state["ox_run"]
    assert set(saved["summary"].label) == {"NA", "003"}
    assert set(saved["runs"].label) == {"NA", "003"}
    assert set(saved["paired_endpoints"].baseline) == {"NA"}
    assert "Scalar bias" not in app.selectbox(key="ox_metric").options
    assert "Signed bias mismatch" in app.selectbox(key="ox_metric").options
    assert not app.exception and not app.error
