"""Centering comparisons from Streamlit through saved Explorer bundles."""
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from src import optimizer_ui as ui


ENTRY = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def open_explorer():
    app = AppTest.from_file(ENTRY, default_timeout=30).run()
    return app.selectbox(key="workspace").set_value("Optimizer Explorer").run()


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "RESULTS", tmp_path/"optimizers")
    monkeypatch.setattr(ui, "PILOT", tmp_path/"pilot")
    monkeypatch.setattr(ui, "CENTERING_PILOT", tmp_path/"centering")
    runner = Mock(wraps=ui.backend.run_experiment)
    monkeypatch.setattr(ui.backend, "run_experiment", runner)
    return open_explorer(), runner


def test_paired_comparison_reopen_and_plot_controls(session):
    app, runner = session
    app.radio(key="ox_mode").set_value("Compare centering modes").run()
    arms = list(ui.CENTERING_ARMS)[:4]
    app.multiselect(key="ox_center_arms").set_value(arms)
    app.text_input(key="ox_center_rates").set_value("0.004, 0.008")
    app.number_input(key="ox_budget_steps").set_value(4)
    app.number_input(key="ox_sgd_batch_size").set_value(2)
    app.number_input(key="ox_reps").set_value(2).run()
    assert not app.exception and not app.error and runner.call_count == 0
    preview = app.dataframe[0].value
    assert len(preview) == 8 and set(preview.lr) == {.004, .008}
    app.button(key="ox_run_button").click().run()
    assert not app.exception and not app.error
    saved = app.session_state["ox_run"]
    entries = saved["config"]["optimizers"]
    assert len(entries) == 8 and len(saved["runs"]) == 16
    assert saved["runs"].groupby("replicate").data_seed_sequence.nunique().eq(1).all()
    assert any("enforce zero bias mismatch" in c.value for c in app.caption)
    for metric in ("Feature risk", "Bias risk (½ mismatch²)", "Signed bias mismatch"):
        app.selectbox(key="ox_metric").set_value(metric).run()
        assert not app.exception
    app.radio(key="ox_view").set_value("Stability").run()
    app.download_button(key="ox_png").click().run()
    app.radio(key="ox_view").set_value("Learning-rate sensitivity").run()
    app.selectbox(key="ox_rate_metric").set_value("Feature risk").run()
    app.checkbox(key="ox_rate_ci").uncheck().run()
    assert not app.exception and runner.call_count == 1
    series = ui.sensitivity_series(saved)
    assert len(series) == 4
    for _, frame in series:
        assert frame.matrix_rate.tolist() == [.004, .008] and frame.n_available.eq(2).all()
    app.text_input(key="ox_center_rates").set_value("0.01, 0.01").run()
    assert app.button(key="ox_run_button").disabled and app.error and runner.call_count == 1
    app.text_input(key="ox_center_rates").set_value("").run()
    app.multiselect(key="ox_center_arms").set_value(["Exact Centering"]).run()
    assert app.button(key="ox_run_button").disabled
    reopened = open_explorer()
    reopened.button(key="ox_open").click().run()
    assert not reopened.exception and runner.call_count == 1
    pd.testing.assert_frame_equal(saved["summary"], reopened.session_state["ox_run"]["summary"])


def test_model_strategy_available_to_all_algorithms_and_no_scalar_controls(session):
    app, run = session
    app.selectbox(key="ox_centering").set_value("oracle_recentered").run()
    app.radio(key="ox_mode").set_value("Compare optimizers").run()
    assert not app.exception and not app.error
    preview = app.dataframe[0].value
    assert set(preview.algorithm) == set(ui.ALGORITHMS.values())
    assert set(preview.centering_mode) == {"oracle_recentered"}
    assert not any(s.key.endswith("bias_rule") for s in app.selectbox)
    assert not any(s.key.endswith("bias_lr") for s in app.number_input)
    app.radio(key="ox_mode").set_value("Parameter sweep").run()
    assert "Bias learning rate" not in app.selectbox(key="ox_sweep_field").options
    app.selectbox(key="ox_centering").set_value("trainable_bias").run()
    app.selectbox(key="ox_bias_init").set_value("balanced").run()
    assert app.selectbox(key="ox_sgd_bias_rule") and app.number_input(key="ox_sgd_bias_lr")
    assert set(app.dataframe[0].value.bias_initialization) == {"balanced"}
    assert not app.exception and not app.error and run.call_count == 0


def test_sensitivity_separates_other_hyperparameters_and_retains_missing_endpoints():
    # A saved user config may vary a second optimizer parameter as well as its rate.
    entries = [{"label": label, "algorithm": "momentum", "momentum": momentum, "lr": lr}
               for label, momentum, lr in (("a", .8, .01), ("b", .8, .02), ("c", .9, .02))]
    summary = pd.DataFrame({"label": ["a","b","c"], "step": [4]*3, "n_planned": [2]*3,
                            "n_available": [2,1,2], "population_risk_mean": [.8,float("nan"),.9],
                            "population_risk_low": [.7,float("nan"),.8], "population_risk_high": [.9,float("nan"),1.]})
    run = {"config": {"model": {}, "optimizers": entries}, "summary": summary}
    grouped = ui.sensitivity_series(run)
    assert len(grouped) == 2 and len({label for label, _ in grouped}) == 2
    assert grouped[0][1].index.tolist() == ["a","b"]
    assert pd.isna(grouped[0][1].loc["b", "population_risk_mean"])
    assert ui.plot_sensitivity(run, "population_risk", True).startswith(b"\x89PNG")


def test_large_saved_comparison_starts_readable_and_retains_complete_download(session):
    app, runner = session
    # Write a small real bundle directly, then exercise the UI as a fresh reader.
    entries = []
    for algorithm in ui.ALGORITHMS.values():
        for mode in ui.MODES:
            for index, rate in enumerate((.005, .01, .02)):
                entries.append(dict(label=f"{algorithm} {mode} {index}", algorithm=algorithm, lr=rate,
                                    centering_mode=mode, batch_size=2))
    runner({"model": {"d": 4, "r": 2, "rs": 2, "replicates": 1},
            "budget": 2, "optimizers": entries}, ui.CENTERING_PILOT/"comparison")
    runner.reset_mock()
    app.run()
    app.button(key="ox_open").click().run()
    assert not app.exception and app.selectbox(key="ox_show_algorithm").value == "sgd"
    assert app.selectbox(key="ox_show_rate_Trajectories").value == .01
    assert any("3 of 36 conditions" in c.value for c in app.caption)
    app.selectbox(key="ox_show_algorithm").set_value("polar").run()
    app.radio(key="ox_view").set_value("Learning-rate sensitivity").run()
    assert any("9 of 36 conditions" in c.value for c in app.caption)
    app.selectbox(key="ox_show_algorithm").set_value("all").run()
    assert any("36 of 36 conditions" in c.value for c in app.caption)
    assert len(app.session_state["ox_run"]["runs"]) == 36
    assert not app.exception and runner.call_count == 0
