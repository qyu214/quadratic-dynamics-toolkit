from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from scripts.benchmark_parallel import run_study
from src.comparison import summarize_results
from src.dgps import initialize_bias, initialize_student, make_diagonal_model
from src.experiment_config import ExperimentConfig, SimulationConfig
from src.experiments import run_experiment, simulate, simulate_experiment
from src.methods import population_risk_and_gradients, solve_paper_population_gf
from src.methods_optimized import low_rank_field
from src.metrics import rank_risk_floor


def small_spec():
    return {"study_id": "test", "base": {"d": 8, "rs": 2, "replicates": 2,
            "time_max": 1, "n_time_points": 7, "seed": 19},
            "conditions": [{"label": "full", "r": 8}, {"label": "truncated", "r": 3}]}


@pytest.mark.parametrize("r,rs", [(1, 1), (3, 2), (3, 3), (3, 5), (8, 2), (8, 10)])
def test_truncated_teacher_normalization_and_attainable_floor(r, rs):
    d, alpha, beta = 8, 0.6, 0.2
    lam, B = make_diagonal_model(d, beta, alpha, r)
    assert np.count_nonzero(np.diag(B)) == r
    np.testing.assert_allclose(np.linalg.norm(lam * np.diag(B)), 1, rtol=1e-14)
    # Explicitly construct the optimal PSD rank-rs student and its optimal bias.
    W = np.zeros((d, rs))
    for i in range(min(r, rs)):
        W[i, i] = np.sqrt(rs * B[i, i])
    b = np.sum(lam * np.sum(W * W, axis=1)) / rs
    actual = population_risk_and_gradients(W, b, lam, B)[0]
    floor = rank_risk_floor(d, beta, alpha, rs, r)
    np.testing.assert_allclose(actual, floor, rtol=1e-13, atol=1e-28)
    if rs >= r:
        assert floor == 0.0


@pytest.mark.parametrize("r,rs,alpha,beta", [(8, 2, 0.35, 0.35), (3, 2, 0.8, 0.1),
                                           (3, 5, 0.1, 0.8), (1, 1, 0, 0)])
def test_interface_matches_original_dense_gf(r, rs, alpha, beta):
    cfg = SimulationConfig(d=8, r=r, rs=rs, alpha=alpha, beta=beta, seed=17,
                           replicates=1, time_max=3, n_time_points=17)
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, cfg.d, cfg.rs, 0]))
    W = initialize_student(rng, cfg.d, cfg.rs, cfg.initialization_std)
    b = initialize_bias(rng, cfg.bias_initialization)
    lam, B = make_diagonal_model(cfg.d, beta, alpha, r)
    _, grad, e, _ = population_risk_and_gradients(W, b, lam, B)
    dW, e_low_rank = low_rank_field(W, b, lam, lam**2 * np.diag(B))
    np.testing.assert_allclose(dW, -rs * grad, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(e_low_rank, e, rtol=1e-11, atol=1e-12)
    t, risks, mismatch = solve_paper_population_gf(W, b, lam, B, cfg.build_times(),
                                                  delta=cfg.delta, rtol=cfg.rtol, atol=cfg.atol)
    raw = simulate(cfg)
    np.testing.assert_array_equal(raw.time, t)
    np.testing.assert_allclose(raw.population_risk, risks, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(raw.bias_mismatch, mismatch, rtol=1e-8, atol=1e-9)
    assert np.all(np.diff(raw.population_risk) < 1e-8)
    assert np.all(raw.population_risk >= raw.rank_floor - 1e-10)


def test_matches_project3_runner_with_same_settings():
    legacy = {"dimension": 8, "student_widths": [2], "covariance_exponents": [0.2, 0.6],
              "teacher_exponent": 0.4, "teacher_rank": 3, "n_replicates": 2,
              "master_seed": 19, "initialization_std": 0.15, "bias_initialization": "zero",
              "time_grid": "linear", "time_max": 1, "n_time_points": 7,
              "rtol": 1e-8, "atol": 1e-10}
    spec = {"base": {"d": 8, "rs": 2, "r": 3, "alpha": 0.4, "replicates": 2,
            "seed": 19, "initialization_std": 0.15, "bias_initialization": "zero",
            "time_grid": "linear", "time_max": 1, "n_time_points": 7},
            "sweep": {"parameter": "beta", "values": [0.2, 0.6]}}
    old = pd.DataFrame(run_study(legacy, 1), columns=["d", "rs", "replicate", "beta", "alpha",
                                                   "time", "population_risk", "bias_mismatch"])
    new = simulate_experiment(spec)[old.columns]
    keys = ["beta", "replicate", "time"]
    pd.testing.assert_frame_equal(old.sort_values(keys).reset_index(drop=True),
                                  new.sort_values(keys).reset_index(drop=True), check_exact=True)


def test_seed_order_and_parallel_reproducibility():
    spec = small_spec()
    serial = simulate_experiment(spec)
    pd.testing.assert_frame_equal(serial, simulate_experiment(spec), check_exact=True)
    pd.testing.assert_frame_equal(serial, simulate_experiment(spec, workers=2), check_exact=True)
    reversed_spec = {**spec, "conditions": list(reversed(spec["conditions"]))}
    ordered = lambda df: df.sort_values(["condition_id", "replicate", "time"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(serial), ordered(simulate_experiment(reversed_spec)), check_exact=True)
    changed = simulate_experiment({**spec, "base": {**spec["base"], "seed": 20}})
    assert not np.array_equal(serial.population_risk, changed.population_risk)
    initial = serial[serial.time == 0]
    assert initial.groupby("condition_id").population_risk.nunique().eq(2).all()
    assert initial.groupby("replicate").seed_sequence.nunique().eq(1).all()


def test_summary_keeps_rank_initialization_and_solver_conditions_separate():
    spec = small_spec()
    spec["conditions"] += [{"label": "small init", "r": 3, "initialization_std": 0.01},
                           {"label": "tight", "r": 3, "rtol": 1e-9}]
    raw = simulate_experiment(spec)
    summary, endpoints = summarize_results(raw)
    assert len(summary) == 4 * 7 and len(endpoints) == 4
    assert summary.n.eq(2).all()
    assert endpoints.final_time.eq(1).all()
    for _, group in summary.groupby("condition_id"):
        row = group.iloc[0]
        expected = rank_risk_floor(int(row.d), row.beta, row.alpha, int(row.rs), int(row.r))
        np.testing.assert_allclose(group.rank_floor, expected, rtol=1e-14)
        initial = raw[(raw.condition_id == row.condition_id) & (raw.time == row.time)].population_risk
        np.testing.assert_allclose(row.mean_risk, initial.mean(), rtol=1e-14)
        np.testing.assert_allclose(row.sd_risk, initial.std(ddof=1), rtol=1e-14)
        np.testing.assert_allclose(row.mcse_risk, initial.std(ddof=1) / np.sqrt(2), rtol=1e-14)
        assert row.ci95_low < row.mean_risk < row.ci95_high
    with pytest.raises(ValueError, match="duplicate"):
        summarize_results(pd.concat([raw, raw]))


def test_explicit_grid_and_solver_step_controls():
    cfg = SimulationConfig(d=4, r=2, rs=3, replicates=1, time_max=0.3,
                           time_grid="explicit", times=[0, 0.07, 0.3], max_step=0.005,
                           first_step=0.001, bias_initialization="zero", initialization_std=0.1)
    raw = simulate(cfg)
    np.testing.assert_array_equal(raw.time, cfg.times)
    reference = simulate(replace(cfg, max_step=None, first_step=None))
    np.testing.assert_allclose(raw.population_risk, reference.population_risk, rtol=1e-8, atol=1e-10)
    summary, _ = summarize_results(raw)
    assert summary[["sd_risk", "mcse_risk", "ci95_low", "ci95_high"]].isna().all().all()


def test_save_artifacts_and_replay(tmp_path):
    output = run_experiment(small_spec(), tmp_path / "run")
    expected = ["config.json", "resolved_config.json", "conditions.json", "metadata.json",
                "trajectories.csv", "summary.csv", "endpoints.csv"]
    expected += [f"figures/learning_curves_{scale}.{ext}" for scale in ("linear", "loglog")
                 for ext in ("png", "pdf")]
    assert all((output / name).stat().st_size > 0 for name in expected)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["status"] == "complete" and metadata["trajectory_count"] == 4
    assert metadata["timepoint_rows"] == 28
    resolved = json.loads((output / "resolved_config.json").read_text())
    expected_raw = simulate_experiment(ExperimentConfig.from_dict(resolved))
    converters = {name: float for name in expected_raw.select_dtypes("float").columns}
    pd.testing.assert_frame_equal(pd.read_csv(output / "trajectories.csv", converters=converters),
                                  expected_raw, check_exact=True)
    with pytest.raises(FileExistsError):
        run_experiment(small_spec(), output)


def test_failure_is_recorded_and_invalid_inputs_do_not_create_output(tmp_path, monkeypatch):
    output = tmp_path / "bad"
    with pytest.raises(ValueError):
        run_experiment({"base": {"r": 0}}, output)
    assert not output.exists()
    def fail(*args, **kwargs):
        raise RuntimeError("test solver failure")
    monkeypatch.setattr("src.experiments.simulate_experiment", fail)
    with pytest.raises(RuntimeError, match="test solver failure"):
        run_experiment(small_spec(), output)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["status"] == "failed" and "test solver failure" in metadata["error"]
