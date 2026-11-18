import json
import sys
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src import experiments, ui_support as ui
from src.experiment_config import ExperimentConfig


def specification(relation="alpha+beta", c=1., betas=None):
    return {"study_id": "constrained", "base": {"d": 6, "r": 3, "rs": 2,
            "replicates": 1, "time_max": .2, "n_time_points": 5, "seed": 47},
            "constrained_sweep": {"relation": relation, "c": c,
                                   "beta_values": [.75, 0., .25] if betas is None else betas}}


@pytest.mark.parametrize("relation,betas", [("alpha+beta", [.75, 0., .25]),
                                           ("alpha+2*beta", [.375, 0., .125])])
def test_generate_ordered_conditions_and_match_explicit_experiment(relation, betas):
    spec = specification(relation, betas=betas)
    spec["base"].update(alpha=9., beta=9., initialization_std=.1, bias_initialization="zero",
                         method="DOP853", state_storage="stream")
    constrained = ExperimentConfig.from_dict(spec)
    assert [c.config.alpha for c in constrained.conditions] == [.25, 1., .75]
    assert [c.config.beta for c in constrained.conditions] == betas
    assert all(c.config.r == 3 and c.config.seed == 47 for c in constrained.conditions)
    manual = {"study_id": spec["study_id"], "base": spec["base"], "conditions": [
        {"label": f"beta={b}", "alpha": a, "beta": b} for a, b in zip([.25, 1., .75], betas)]}
    explicit = ExperimentConfig.from_dict(manual)
    assert constrained == explicit
    assert constrained.to_dict() == explicit.to_dict()
    pd.testing.assert_frame_equal(experiments.simulate_experiment(constrained),
                                  experiments.simulate_experiment(explicit), check_exact=True)
    assert ExperimentConfig.from_dict(constrained.input_dict()) == constrained
    assert ExperimentConfig.from_dict(constrained.to_dict()) == constrained


@pytest.mark.parametrize("relation,weight", [("alpha+beta", 1), ("alpha+2*beta", 2)])
@pytest.mark.parametrize("constant", [0., .3, .7, 1., 1e100])
def test_constraint_boundary_and_decimal_constants(relation, weight, constant):
    betas = [0.] if constant == 0 else [0., constant/(3*weight), constant/weight]
    config = ExperimentConfig.from_dict(specification(relation, constant, betas))
    for condition in config.conditions:
        c = condition.config
        assert np.isfinite(c.alpha) and c.alpha >= 0
        assert c.alpha + weight*c.beta == pytest.approx(constant, rel=2e-15, abs=0)
    if constant:
        assert config.conditions[-1].config.alpha == 0


@pytest.mark.parametrize("bad", [
    None, {}, {"extra": 1}, {"relation": "alpha-beta"}, {"relation": []},
    {"c": -1}, {"c": True}, {"c": float("nan")}, {"c": float("inf")}, {"c": "1"},
    {"beta_values": []}, {"beta_values": "0.1,0.2"}, {"beta_values": [True]},
    {"beta_values": [-.1]}, {"beta_values": [float("nan")]}, {"beta_values": [float("inf")]},
    {"beta_values": [1.1]}, {"beta_values": [.1, .10]},
    {"relation": "alpha+2*beta", "beta_values": [.6]},
    {"relation": "alpha+2*beta", "beta_values": [1e308]},
])
def test_reject_invalid_constraints(bad):
    spec = specification()
    spec["constrained_sweep"] = ({**spec["constrained_sweep"], **bad} if bad else bad)
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict(spec)


@pytest.mark.parametrize("extra", [{"sweep": {"parameter": "beta", "values": [.1]}},
                                    {"conditions": [{"alpha": .2}]}])
def test_modes_are_mutually_exclusive(extra):
    with pytest.raises(ValueError, match="only one"):
        ExperimentConfig.from_dict({**specification(), **extra})


def test_inherited_parameters_still_validate():
    spec = specification()
    spec["base"]["r"] = 7
    with pytest.raises(ValueError, match="r must be <= d"):
        ExperimentConfig.from_dict(spec)


@pytest.mark.parametrize("relation,betas", [("alpha+beta", "0, 0.35, 0.7"),
                                           ("alpha+2*beta", "0\n0.175\n0.35")])
def test_ui_saves_recipe_and_expansion_and_replays(tmp_path, relation, betas):
    spec = specification()
    experiment = ui.build_experiment(spec["base"], "Constrained sweep", relation=relation, c=.7, values=betas)
    run = ui.execute_experiment(experiment, tmp_path/"run")
    recipe = json.loads(run.files["config.json"])
    assert recipe["constrained_sweep"] == experiment.constrained_sweep.to_dict()
    assert "conditions" not in recipe
    assert "constrained_sweep" not in run.config
    assert len(run.config["conditions"]) == 3
    pd.testing.assert_frame_equal(experiments.simulate_experiment(recipe),
                                  experiments.simulate_experiment(run.config), check_exact=True)
    pd.testing.assert_frame_equal(experiments.simulate_experiment(recipe),
                                  experiments.simulate_experiment(recipe, workers=2), check_exact=True)
    assert run.metadata["status"] == "complete"
    assert len(run.endpoints) == 3
    with ZipFile(BytesIO(run.archive())) as archive:
        assert json.loads(archive.read("config.json")) == recipe
        assert archive.read("solver_diagnostics.csv") == run.files["solver_diagnostics.csv"]
    assert ui.load_run(run.path).config == run.config


def test_cli_preview_validates_without_execution_or_output(tmp_path, monkeypatch, capsys):
    path = tmp_path/"input.json"; path.write_text(json.dumps(specification()))
    output = tmp_path/"unused"
    monkeypatch.setattr(sys, "argv", ["experiments", "--config", str(path), "--preview",
                                     "--output", str(output), "--workers", "2"])
    def forbidden(*args, **kwargs):
        pytest.fail("Preview must not start or save a run")
    monkeypatch.setattr(experiments, "run_experiment", forbidden)
    experiments.main()
    preview = json.loads(capsys.readouterr().out)
    assert preview["workers"] == 2
    assert [c["alpha"] for c in preview["conditions"]] == [.25, 1., .75]
    assert not output.exists()
    path.write_text(json.dumps(specification(betas=[2.])))
    with pytest.raises(SystemExit) as error:
        experiments.main()
    assert error.value.code == 2
    assert not output.exists()
