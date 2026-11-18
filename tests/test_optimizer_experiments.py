import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.optimizer_experiments import run_experiment, validate
from src.sgd import SGDConfig, solve_minibatch_sgd
from src.sgd_experiments import initial_state


def demo():
    return json.loads((Path(__file__).resolve().parents[1]/"configs/optimizer_demo.json").read_text())


def frame(directory, name):
    path = directory / f"{name}.csv"
    floats = pd.read_csv(path).select_dtypes("float").columns
    return pd.read_csv(path, converters={k: lambda x: float(x) if x else np.nan for k in floats})


def test_run_replay_pairing_and_original_sgd(tmp_path):
    spec = demo()
    # Unequal batch sizes force different step counts under a common sample budget.
    spec["optimizers"][0].update(lr=.004, batch_size=16)
    spec["budget"] = 128
    spec["model"]["replicates"] = 2
    output = run_experiment(spec, tmp_path/"first")
    replay = run_experiment(json.loads((output/"resolved_config.json").read_text()), tmp_path/"second")
    raw, runs = frame(output, "trajectories"), frame(output, "runs")
    assert runs.groupby("replicate").initial_state_sha256.nunique().eq(1).all()
    assert runs.samples_planned.eq(128).all()
    assert runs.steps_planned.nunique() == 2
    pd.testing.assert_frame_equal(raw.drop(columns="elapsed_seconds"),
                                  frame(replay, "trajectories").drop(columns="elapsed_seconds"), check_exact=True)
    cfg = SimulationConfig(**validate(spec)["model"])
    lam, teacher = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    W, b, _ = initial_state(cfg, 0)
    sgd = solve_minibatch_sgd(W, b, lam, teacher, SGDConfig(learning_rate=.001, batch_size=16,
                             steps=8, save_every=4, seed=spec["data_seed"]), replicate=0)
    path = raw[(raw.label == "SGD") & (raw.replicate == 0)]
    np.testing.assert_array_equal(path.population_risk, sgd.risks)
    np.testing.assert_array_equal(path.bias_mismatch, sgd.bias_mismatch)
    endpoints = raw[raw.samples == 128].pivot(index="replicate", columns="label", values="population_risk")
    paired = frame(output, "paired_endpoints")
    for row in paired[paired.metric == "population_risk"].itertuples():
        assert row.n_available == 2
        assert row.mean == pytest.approx((endpoints[row.label]-endpoints[row.baseline]).mean())
    with pytest.raises(FileExistsError):
        run_experiment(spec, output)


def test_finite_growth_and_nonfinite_outcomes_are_retained(tmp_path):
    spec = demo()
    spec.update(protocol="steps", budget=16, save_every=16)
    spec["optimizers"] = [dict(label="failure", algorithm="sgd", lr=1e35),
                          dict(label="finite growth", algorithm="polar", lr=10.),
                          dict(label="control", algorithm="sgd", lr=.001)]
    spec["model"]["replicates"] = 2
    output = run_experiment(spec, tmp_path/"outcomes")
    runs = frame(output, "runs")
    assert set(runs.status) == {"bounded_finite", "exploding_finite", "nonfinite"}
    raw = frame(output, "trajectories")
    for row in runs[runs.status == "nonfinite"].itertuples():
        before_failure = raw[(raw.label == row.label) & (raw.replicate == row.replicate)]
        assert before_failure.step.max() == row.last_finite_step == row.failure_step-1
    summary = frame(output, "summary")
    missing = summary[(summary.label == "failure") & (summary.step == 16)].iloc[0]
    assert missing.n_available == 0 and np.isnan(missing.population_risk_mean)
    paired = frame(output, "paired_endpoints")
    assert paired[paired.baseline == "failure"]["mean"].isna().all()


def test_invalid_budget_label_model(tmp_path):
    for change in (dict(budget=63), dict(model=dict(r=100)), dict(optimizers=[{"label":"a"},{"label":"a"}])):
        with pytest.raises(ValueError):
            run_experiment({**demo(), **change}, tmp_path/"invalid")
    assert not (tmp_path/"invalid").exists()


def test_interval_scaling_for_extreme_finite_paths():
    from src.optimizer_experiments import _statistics
    tiny = _statistics([1e-250, 3e-250], 2)
    ordinary = np.array(_statistics([1., 3.], 2))*1e-250
    np.testing.assert_allclose(tiny, ordinary, rtol=2e-15, atol=0)
    mean, low, high, sd = _statistics([0., 1e308], 2)
    assert mean == 5e307 and np.isnan(low) and np.isnan(high)
