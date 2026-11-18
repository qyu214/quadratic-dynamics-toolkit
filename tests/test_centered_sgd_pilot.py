"""Checks for path pairing, replay, failure prefixes and both operational outcomes."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from scripts import centered_sgd_pilot as pilot
from scripts.lr_pilot import explorer_spec, model
from scripts.reliable_rate_pilot import trajectory_runner
from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.optimizer_experiments import validate
from src.sgd import sample_batch
from src.sgd_experiments import initial_state


SETTINGS = model(16, .6, "standard")
CFG = SimulationConfig(**SETTINGS, seed=70101)


@pytest.mark.parametrize("lr", [.016, 1e35])
def test_joint_path_exactly_replays_explorer_through_last_finite_update(lr):
    spec = explorer_spec(SETTINGS, 12, 1, {"original": lr}, (CFG.seed, 70102), 2)
    spec["save_every"] = 1
    cfg = validate(spec)
    expected, info = trajectory_runner(cfg)(cfg["optimizers"][0], 1)
    points, actual = pilot.run_path(CFG, 70102, "joint", lr, 1, 12)
    for field in ("step", "population_risk", "bias_mismatch"):
        np.testing.assert_array_equal([p[field] for p in points], [p[field] for p in expected])
    for name in ("initial_seed_sequence", "data_seed_sequence", "noise_seed_sequence", "status",
                 "failure_step", "last_finite_step"):
        assert actual[name] == info[name]
    for p in points:
        np.testing.assert_allclose(p["feature_risk"] + p["bias_risk"], p["population_risk"], rtol=1e-14)


@pytest.mark.parametrize("method", ["centered", "oracle_raw"])
def test_trace_models_replay_independent_online_formulas_and_do_not_use_initial_b(method):
    horizon, lr = 13, .016
    points, info = pilot.run_path(CFG, 70102, method, lr, 1, horizon)
    rows_again, again = pilot.run_path(replace(CFG, bias_initialization="zero"), 70102, method, lr, 1, horizon)
    assert points == rows_again
    assert info["initial_trainable_bias"] is again["initial_trainable_bias"] is None
    assert info["complete"]
    W, _, _ = initial_state(CFG, 1)
    lam, teacher = make_diagonal_spectrum(CFG.d, CFG.beta, CFG.alpha, CFG.r)
    rng_x, rng_n = (np.random.default_rng(json.loads(info[k]))
                    for k in ("data_seed_sequence", "noise_seed_sequence"))
    Sigma = np.diag(lam)
    for step, row in enumerate(points):
        if step:
            X, y = sample_batch(rng_x, rng_n, 1, lam, teacher, 0.)
            x = X[0]
            centered = np.outer(x, x) - Sigma
            residual = np.sum(W * (centered @ W)) / CFG.rs - y[0]
            weight_direction = centered if method == "centered" else np.outer(x, x)
            W -= (2*lr/CFG.rs)*residual*(weight_direction @ W)
        error = (W @ W.T / CFG.rs - np.diag(teacher)) * np.sqrt(lam[:, None] * lam)
        assert row["step"] == row["samples"] == step
        assert row["population_risk"] == row["feature_risk"]
        assert row["population_risk"] == pytest.approx(np.sum(error*error), rel=3e-14)
        assert row["bias_risk"] == row["bias_mismatch"] == 0.


def test_pairing_within_dimension_across_spectra_rates_and_methods():
    seen = []
    for d, beta, method, rate in ((16, 0., "joint", .008), (16, 0., "centered", .016),
                                  (16, .6, "oracle_raw", .032), (32, .6, "centered", .008)):
        cfg = SimulationConfig(**model(d, beta, "standard"), seed=70101)
        points, info = pilot.run_path(cfg, 70102, method, rate, 1, 8)
        seen.append((points, info))
    for key in ("initial_weight_sha256", "data_seed_sequence", "initial_seed_sequence"):
        assert len({info[key] for _, info in seen[:3]}) == 1
        assert seen[0][1][key] != seen[-1][1][key]
    assert seen[0][0][0]["feature_risk"] == seen[1][0][0]["feature_risk"]
    assert seen[0][0][0]["population_risk"] > seen[0][0][0]["feature_risk"]


@pytest.mark.parametrize("method", pilot.METHODS)
def test_large_finite_excursions_retain_terminal_risks(method):
    points, info = pilot.run_path(CFG, 70102, method, 10., 1, 4)
    assert info["complete"] and info["failure_step"] is None
    assert info["status"] == "exploding_finite"
    assert info["total_terminal_risk"] == points[-1]["population_risk"] > 1e10
    assert info["feature_terminal_risk"] == points[-1]["feature_risk"]
    assert info["feature_finite_excursion"] and not info["feature_success"]


@pytest.mark.parametrize("method", pilot.METHODS)
def test_nonfinite_is_a_failure_and_keeps_prior_finite_excursion(method):
    points, info = pilot.run_path(CFG, 70102, method, 1e20, 1, 16)
    assert info["status"] == "nonfinite" and not info["complete"]
    assert info["failure_step"] == len(points)
    assert info["last_finite_step"] == points[-1]["step"]
    for prefix in ("feature_", "total_"):
        assert not info[prefix+"success"]
        assert info[prefix+"finite_excursion"]
        assert info[prefix+"terminal_risk"] is None
        assert info[prefix+"sustained_down"] is None


def test_saved_bundle_replays_and_keeps_each_planned_path(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "DIMS", (16,))
    monkeypatch.setattr(pilot, "BETAS", (.6,))
    monkeypatch.setattr(pilot, "RATES", (.016,))
    monkeypatch.setattr(pilot, "HORIZON", 12)
    monkeypatch.setattr(pilot, "REPLICATES", 1)
    for name in pilot.THREAD_VARS:
        monkeypatch.setenv(name, "1")
    folder = tmp_path/"small"
    pilot.run(folder)
    plan = json.loads((folder/"plan.json").read_text())
    meta = json.loads((folder/"metadata.json").read_text())
    rows = pd.read_csv(folder/"trajectories.csv.gz")
    runs = pd.read_csv(folder/"runs.csv")
    assert meta["status"] == "complete" and meta["paths"] == len(runs) == 3
    assert meta["finite_state_rows"] == len(rows) == 3*13
    cfg = SimulationConfig(**plan["models"][0])
    for method in plan["methods"]:
        saved = rows[rows.method == method]
        path, _ = pilot.run_path(cfg, plan["data_seed"], method, plan["matrix_rates"][0], 0, plan["horizon"])
        np.testing.assert_allclose(saved["feature_risk"], [p["feature_risk"] for p in path], rtol=5e-15)
    with pytest.raises(FileExistsError):
        pilot.run(folder)
