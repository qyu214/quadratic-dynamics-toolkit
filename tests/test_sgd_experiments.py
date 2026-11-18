import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.comparison import summarize_results
from src.experiments import simulate_experiment
from src.sgd_experiments import SGDExperimentConfig, run_sgd_experiment, simulate_sgd_experiment


def spec():
    return dict(study_id="test_sgd", model=dict(d=4, r=3, rs=2, replicates=2), sgd=[
        dict(label="small", learning_rate=.001, steps=20, batch_size=16, save_every=5),
        dict(label="noisy", learning_rate=.002, steps=10, batch_size=8, save_every=5, noise_std=.5)])


def test_matches_existing_gf_runner_and_pairing():
    experiment = SGDExperimentConfig.from_dict(spec())
    raw, diag = simulate_sgd_experiment(experiment)
    original = simulate_experiment(dict(study_id="gf", base=experiment.model.to_dict()))
    gf = raw[raw.algorithm == "GF"].reset_index(drop=True)
    for field in ("time", "population_risk", "bias_mismatch", "seed_sequence"):
        np.testing.assert_array_equal(gf[field], original[field])
    initial = raw[raw.time == 0]
    assert initial.groupby("replicate").initial_state_sha256.nunique().eq(1).all()
    assert initial.groupby("replicate").population_risk.nunique().eq(1).all()
    assert initial.groupby("replicate").bias_mismatch.nunique().eq(1).all()
    np.testing.assert_allclose(raw.expected_noisy_loss, raw.population_risk + raw.noise_std**2/2)
    assert raw.groupby("condition_id").label.nunique().eq(1).all()
    summary, _ = summarize_results(raw)
    assert summary.n.eq(2).all()
    assert diag[diag.algorithm == "SGD"].sample_count.tolist() == [320., 80., 320., 80.]


def test_reordering_conditions_does_not_change_results():
    a = spec()
    b = copy.deepcopy(a)
    b["sgd"].reverse()
    keys = ["label", "replicate", "time"]
    first, second = [simulate_sgd_experiment(s)[0].sort_values(keys).reset_index(drop=True) for s in (a, b)]
    pd.testing.assert_frame_equal(first, second, check_exact=True)


def test_saved_bundle_replay_and_no_overwrite(tmp_path):
    output = run_sgd_experiment(spec(), tmp_path / "run")
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["status"] == "complete" and metadata["experimental"]
    assert metadata["trajectory_count"] == 6
    resolved = json.loads((output / "resolved_config.json").read_text())
    replay = simulate_sgd_experiment(resolved)[0]
    converters = {k: lambda value: float(value) if value else np.nan
                  for k in replay.select_dtypes("float").columns}
    saved = pd.read_csv(output / "trajectories.csv", converters=converters)
    pd.testing.assert_frame_equal(saved, replay, check_exact=True)
    errors = pd.read_csv(output / "paired_errors.csv")
    assert errors.population_risk_gf.notna().all()
    for name in ("learning_curves_linear.png", "learning_curves_loglog.pdf"):
        assert (output / "figures" / name).stat().st_size > 1000
    with pytest.raises(FileExistsError):
        run_sgd_experiment(spec(), output)


def test_failed_run_saves_status_and_original_config(tmp_path, monkeypatch):
    from src.sgd import SGDStabilityError
    def fail(*args, **kwargs):
        raise SGDStabilityError(7, "test nonfinite update")
    monkeypatch.setattr("src.sgd_experiments.solve_minibatch_sgd", fail)
    with pytest.raises(SGDStabilityError):
        run_sgd_experiment(spec(), tmp_path / "failed")
    metadata = json.loads((tmp_path / "failed/metadata.json").read_text())
    assert metadata["status"] == "failed" and metadata["failure_step"] == 7
    assert "small, replicate 0" in metadata["error"]
    assert json.loads((tmp_path / "failed/config.json").read_text()) == spec()


@pytest.mark.parametrize("change", [dict(sgd=[]), dict(sgd=[dict(unknown=1)]),
    dict(sgd=[dict(label="GF")]), dict(sgd=[{}, {}]), dict(model=dict(time_max=1)),
    dict(model=dict(d=4, r=5)), dict(study_id="../bad"), dict(workers=2),
    dict(sgd=[dict(steps=3), dict(steps=4)])])
def test_invalid_experiment_config(change):
    with pytest.raises(ValueError):
        SGDExperimentConfig.from_dict({**spec(), **change})
