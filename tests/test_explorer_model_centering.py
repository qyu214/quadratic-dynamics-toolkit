"""Integration of model centering with Explorer validation, numerical risk and replay."""
import json

import numpy as np
import pandas as pd
import pytest

from src.experiment_config import SimulationConfig
from src.optimizer_experiments import run_experiment, validate
from src.risk import population_risk


def test_global_defaults_condition_overrides_and_legacy_model():
    spec = {"model": {"centering_mode": "oracle_recentered", "bias_initialization": "balanced"},
            "optimizers": [{"label": "raw", "algorithm": "momentum"},
                           {"label": "joint", "algorithm": "momentum", "centering_mode": "trainable_bias"},
                           {"label": "zero", "algorithm": "momentum", "centering_mode": "trainable_bias",
                            "bias_initialization": "zero"}]}
    cfg = validate(spec)
    assert [(entry["centering_mode"], entry["bias_initialization"]) for entry in cfg["optimizers"]] == [
        ("oracle_recentered", "not_applicable"), ("trainable_bias", "balanced"), ("trainable_bias", "zero")]
    assert validate(cfg) == cfg
    legacy = validate({"optimizers": [{"label": "archive"}]})
    assert SimulationConfig(**legacy["model"]).bias_initialization == "normal"
    assert legacy["optimizers"][0]["centering_mode"] == "trainable_bias"
    for settings in ({"centering_mode": "sample_mean"}, {"bias_initialization": "typo"},
                     {"centering_mode": "trainable_bias", "bias_initialization": "not_applicable"}):
        with pytest.raises(ValueError):
            validate({"optimizers": [{"label": "invalid", **settings}]})


def test_paired_states_scalar_semantics_and_saved_replay_for_all_optimizers(tmp_path):
    spec = {"model": {"d": 8, "rs": 3, "r": 4, "replicates": 2}, "budget": 3, "save_every": 1,
            "noise_std": .2, "optimizers": []}
    for algo in ("sgd", "momentum", "polar", "muon"):
        for name, mode, init in (("joint", "trainable_bias", "normal"), ("balanced", "trainable_bias", "balanced"),
                                 ("exact", "exact_centering", "normal"), ("oracle", "oracle_recentered", "zero")):
            spec["optimizers"].append(dict(label=f"{algo}/{name}", algorithm=algo, batch_size=3, lr=.013,
                                           bias_rule="adam", centering_mode=mode, bias_initialization=init))
    path = run_experiment(spec, tmp_path/"first")
    replay = run_experiment(json.loads((path/"resolved_config.json").read_text()), tmp_path/"replay")
    for name in ("trajectories", "runs", "summary", "paired_endpoints"):
        def numerical(folder):
            table = pd.read_csv(folder/f"{name}.csv")
            if name == "paired_endpoints":
                table = table[table.metric != "elapsed_seconds"]
            return table.loc[:, ~table.columns.str.startswith("elapsed_seconds")]
        pd.testing.assert_frame_equal(numerical(path), numerical(replay), check_exact=True)

    raw = pd.read_csv(path/"trajectories.csv")
    runs = pd.read_csv(path/"runs.csv")
    for identity in ("initial_weight_sha256", "initial_seed_sequence", "data_seed_sequence", "noise_seed_sequence"):
        assert runs.groupby("replicate")[identity].nunique().eq(1).all()
    assert runs[runs.replicate == 0].initial_weight_sha256.iloc[0] != runs[runs.replicate == 1].initial_weight_sha256.iloc[0]
    np.testing.assert_allclose(raw.population_risk, raw.feature_risk+raw.bias_risk, rtol=2e-15)
    structural = raw[raw.centering_mode != "trainable_bias"]
    assert structural.bias.isna().all() and structural.bias_risk.eq(0).all() and structural.bias_mismatch.eq(0).all()
    assert structural.bias_initialization.eq("not_applicable").all()
    assert raw[raw.centering_mode == "trainable_bias"].bias.notna().all()
    assert raw[raw.step == 0].groupby("replicate").feature_risk.nunique().eq(1).all()
    balanced = raw[raw.bias_initialization == "balanced"]
    assert balanced[balanced.step == 0].bias_mismatch.eq(0).all()
    assert balanced[balanced.step == 1].bias_mismatch.abs().gt(1e-8).all()
    # Balanced trainable and oracle take the identical first matrix update,
    # including Muon's normalization, before the scalar treatments diverge.
    first = raw[raw.step == 1]
    keys = ["algorithm", "replicate"]
    lhs = first[first.bias_initialization == "balanced"].set_index(keys).feature_risk
    rhs = first[first.centering_mode == "oracle_recentered"].set_index(keys).feature_risk
    pd.testing.assert_series_equal(lhs, rhs, check_exact=True)


@pytest.mark.parametrize("evaluator", ["dense", "blocked", "auto"])
def test_record_feature_before_adding_large_bias(evaluator):
    lam, teacher = np.array([1., .6, .3]), np.array([1., 0., 0.])
    W = np.array([[1.+1e-6], [0.], [0.]])
    reference = (W[0,0]**2-1.)**2
    total, error, feature = population_risk(W, 1e10, lam, teacher, evaluator=evaluator, return_feature=True)
    # Recovering F after rounding the total would lose the entire signal.
    assert total - .5*error**2 == 0.
    assert feature == pytest.approx(reference, rel=2e-13, abs=0.)
    structural = population_risk(W, None, lam, teacher, evaluator=evaluator, return_feature=True)
    assert structural == (feature, 0., feature)


@pytest.mark.parametrize("mode", ["exact_centering", "oracle_recentered"])
def test_structural_failures_retain_last_finite_observation(tmp_path, mode):
    path = run_experiment({"model": {"centering_mode": mode, "replicates": 1},
                           "budget": 8, "save_every": 8, "optimizers": [{"algorithm": "sgd", "lr": 1e35}]},
                          tmp_path/"exploded")
    raw = pd.read_csv(path/"trajectories.csv")
    run = pd.read_csv(path/"runs.csv").iloc[0]
    assert run.status == "nonfinite" and run.failure_step == run.last_finite_step+1
    assert raw.step.max() == run.last_finite_step
    assert raw.bias_risk.eq(0).all() and raw.bias.isna().all()
    summary = pd.read_csv(path/"summary.csv")
    assert summary.iloc[-1].n_available == 0 and np.isnan(summary.iloc[-1].feature_risk_mean)
