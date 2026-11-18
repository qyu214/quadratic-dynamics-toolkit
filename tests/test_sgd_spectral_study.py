import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.sgd_spectral_study import (Study, classify_trace, mean_interval, wilson_interval,
    verify_floors, run_comparisons, run_stability, summarize_study, read_frame, require_pilot)
from src.dgps import make_diagonal_spectrum
from src.sgd import SGDConfig, SGDStabilityError, solve_minibatch_sgd
from src.sgd_experiments import initial_state


def spec():
    return json.loads((Path(__file__).resolve().parents[1]/"configs/sgd_spectral_study.json").read_text())


def test_design_constraint_budgets_and_observation_grids():
    study = Study(spec())
    assert len(study.models) == 9 and len(study.conditions) == 162
    for c in study.conditions:
        m, s = c["model"], SGDConfig(**c["sgd"])
        assert m["alpha"] >= 0 and np.isclose(m["alpha"]+m["beta"], .7)
        if c["protocol"] == "fixed_time":
            assert c["final_time"] == 2.
            np.testing.assert_allclose(s.saved_steps()*s.learning_rate, np.linspace(0, 2, 21), atol=1e-15)
        else:
            assert c["samples"] == 65536
            np.testing.assert_array_equal(s.saved_steps()*s.batch_size, np.arange(33)*2048)
    assert {c["final_time"] for c in study.conditions if c["protocol"] == "fixed_budget"} != {2.}


def test_initializations_match_across_beta_without_changing_seed_convention():
    states = {}
    for cfg in Study(spec()).models:
        W, b, seed = initial_state(cfg, 5)
        if cfg.d in states:
            old_W, old_b, old_seed = states[cfg.d]
            np.testing.assert_array_equal(W, old_W)
            assert b == old_b and seed == old_seed
        states[cfg.d] = W, b, seed


def test_d32_reference_check_on_actual_study_time_grid(tmp_path):
    # The long union grid exposed a tight-solver bias discrepancy missed by d=4.
    settings = spec()
    settings["models"] = [settings["models"][0]]
    settings["constraint"]["beta_values"] = [.1]
    settings["replicates"] = 2
    run_comparisons(Study(settings), tmp_path)
    checks = read_frame(tmp_path/"reference_checks.csv")
    assert checks.tight_cross_method_risk.max() < 1e-10
    assert checks.tight_cross_method_bias.max() < 1e-9
    metadata = json.loads((tmp_path/"comparisons_metadata.json").read_text())
    assert metadata["completed_runs"] == 36 and metadata["nonfinite_runs"] == 0


def test_observer_does_not_change_rng_updates_or_exact_risk():
    cfg = Study(spec()).models[0]
    W, b, _ = initial_state(cfg, 0)
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    s = SGDConfig(steps=13, save_every=4, noise_std=.5)
    points = []
    a = solve_minibatch_sgd(W, b, lam, B, s)
    observed = solve_minibatch_sgd(W, b, lam, B, s, observer=lambda *row: points.append(row))
    np.testing.assert_array_equal(a.final_W, observed.final_W)
    assert a.final_b == observed.final_b
    np.testing.assert_array_equal(points, np.column_stack([a.steps, a.risks, a.bias_mismatch]))
    with pytest.raises(ValueError, match="observer"):
        solve_minibatch_sgd(W, b, lam, B, s, observer=5)


def test_observer_preserves_finite_prefix_when_run_fails():
    cfg = Study(spec()).models[0]
    W, b, _ = initial_state(cfg, 0)
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    points = []
    with pytest.warns(RuntimeWarning), pytest.raises(SGDStabilityError) as failure:
        solve_minibatch_sgd(W, b, lam, B, SGDConfig(learning_rate=10., batch_size=1, steps=30, save_every=1),
                            observer=lambda *row: points.append(row))
    assert points[0][0] == 0 and points[-1][0] < failure.value.step
    assert np.isfinite(points).all()


def test_classification_prefixes_and_threshold_sensitivity():
    trace = [(0, 2., 0.), (1, 3., 1.), (2, 30., 3.), (3, 3e8, 2e4)]
    assert classify_trace(trace, 4, 1, 10) == "stable_observed"
    assert classify_trace(trace, 4, 2, 10) == "exploding_finite"
    assert classify_trace(trace, 4, 2, 100) == "stable_observed"
    assert classify_trace(trace, 4, 4, 10) == "nonfinite"
    with pytest.raises(ValueError):
        classify_trace(trace, None, 5, 10)


def test_uncertainty_does_not_treat_missing_replicates_as_zero_or_success():
    complete = mean_interval([1., 2., 3.], 3)
    assert complete["mean"] == 2. and complete["ci95_low"] < 2 < complete["ci95_high"]
    partial = mean_interval([1., 2.], 3)
    assert partial["mean_available"] == 1.5 and np.isnan(partial["mean"]) and np.isnan(partial["ci95_high"])
    with pytest.raises(ValueError):
        mean_interval([1., np.inf], 2)
    lo, hi = wilson_interval(0, 32)
    assert lo == 0. and .10 < hi < .11
    lo, hi = wilson_interval(32, 32)
    assert .89 < lo < .90 and hi == 1.


@pytest.mark.parametrize("key,value", [("replicates", 1), ("sample_budget", 65537),
    ("time_intervals", 31), ("learning_rates", [.0013]), ("batch_sizes", [32, 32]),
    ("noise_std", -1), ("base", {"d": 256}), ("constraint", {"relation":"alpha+beta","c":.7,"beta_values":[.8]})])
def test_invalid_study_settings(key, value):
    s = spec()
    s[key] = value
    with pytest.raises(ValueError):
        Study(s)


def tiny_spec():
    s = spec()
    s.update(models=[dict(d=4, r=2, rs=1)], replicates=2, learning_rates=[.001, .002],
             batch_sizes=[8, 32], fixed_time=.016, sample_budget=256, time_intervals=4, budget_intervals=4)
    s["stability"].update(learning_rates=[.01, .1], batch_sizes=[1, 8], steps=8,
                           checkpoints=[2, 4, 8], replicates=2, sensitivity_factors=[10., 100.])
    return s


def unit_projection(output):
    # Test fixture only: performance measurements are made by the separate real pilot.
    pd.DataFrame([dict(protocol=p, d=4, projected_sgd_seconds=0.)
                  for p in ("fixed_time", "fixed_budget")]).to_csv(output/"runtime_projection.csv", index=False)


@pytest.fixture
def small_study(tmp_path):
    study = Study(tiny_spec())
    unit_projection(tmp_path)
    run_comparisons(study, tmp_path)
    run_stability(study, tmp_path)
    summarize_study(study, tmp_path)
    return study, tmp_path


def test_common_floors_include_correct_teacher_rank():
    floors = verify_floors(Study(spec()))
    for _, g in floors.groupby("d"):
        np.testing.assert_allclose(g.rank_floor, g.rank_floor.iloc[0], rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(g.rank_floor, g.attainable_dense_floor, rtol=1e-14, atol=1e-15)
    assert floors.groupby("d").rank_floor.first().nunique() == 3


def test_full_small_study_pairing_axes_grouping_and_gap_uncertainty(small_study):
    study, output = small_study
    raw = read_frame(output/"trajectories.csv.gz")
    runs = read_frame(output/"runs.csv")
    assert len(runs) == 48 and runs.status.eq("stable_observed").all()
    assert runs.groupby("replicate").initial_state_sha256.nunique().eq(1).all()
    for _, g in raw.groupby(["model_id", "learning_rate", "batch_size", "replicate", "step"]):
        # Different protocols are the exact same stochastic path at common steps.
        assert g.population_risk.nunique() == 1 and g.bias_mismatch.nunique() == 1
    np.testing.assert_allclose(raw.gap_error, raw.risk_error, atol=1e-15)
    np.testing.assert_allclose(raw.population_risk-raw.rank_floor, raw.gap_to_floor, atol=1e-15)
    summary = read_frame(output/"summary.csv.gz")
    assert summary.n_available.eq(2).all() and summary.n_planned.eq(2).all()
    assert len(summary.condition_id.unique()) == len(study.conditions)
    np.testing.assert_allclose(summary.population_risk_sd, summary.gap_to_floor_sd, atol=1e-14)
    np.testing.assert_allclose(summary.population_risk_ci95_low-summary.rank_floor, summary.gap_to_floor_ci95_low, atol=1e-14)
    endpoints = read_frame(output/"endpoint_summary.csv")
    assert endpoints[endpoints.protocol == "fixed_time"].time.eq(.016).all()
    assert endpoints[endpoints.protocol == "fixed_budget"].samples.eq(256).all()
    assert endpoints[endpoints.protocol == "fixed_budget"].time.nunique() > 1
    errors = read_frame(output/"trajectory_errors.csv.gz")
    first = errors.iloc[0]
    trace = raw[(raw.condition_id == first.condition_id) & (raw.replicate == first.replicate)]
    assert first.risk_rmse == np.sqrt(np.mean(trace.risk_error.to_numpy()**2))
    error_summary = read_frame(output/"trajectory_error_summary.csv")
    assert len(errors) == 48 and error_summary.n_available.eq(2).all()
    probabilities = read_frame(output/"stability_probabilities.csv.gz")
    keys = ["d", "beta", "learning_rate", "batch_size", "checkpoint", "explosion_factor"]
    np.testing.assert_allclose(probabilities.groupby(keys).probability.sum(), 1.)
    assert probabilities.n.eq(2).all()  # checkpoints and thresholds never inflate n
    transitions = read_frame(output/"stability_transitions.csv.gz")
    assert transitions.n_total.eq(2).all()
    with pytest.raises(FileExistsError):
        run_comparisons(study, output)


def test_missing_final_replicate_is_not_replaced_by_its_last_observation(tmp_path, monkeypatch):
    from scripts import sgd_spectral_study as module
    from src.risk import population_risk
    original = module.solve_minibatch_sgd
    def failing(W, b, lam, B, scfg, **kwargs):
        if scfg.batch_size == 32 and scfg.learning_rate == .002 and kwargs["replicate"] == 1:
            risk, bias = population_risk(W, b, lam, B)
            kwargs["observer"](0, risk, bias)
            raise SGDStabilityError(1, "test missing endpoint")
        return original(W, b, lam, B, scfg, **kwargs)
    monkeypatch.setattr(module, "solve_minibatch_sgd", failing)
    study = Study(tiny_spec())
    unit_projection(tmp_path)
    run_comparisons(study, tmp_path)
    run_stability(study, tmp_path)
    summarize_study(study, tmp_path)
    endpoints = read_frame(tmp_path/"endpoint_summary.csv")
    partial = endpoints[(endpoints.batch_size == 32) & (endpoints.learning_rate == .002)]
    assert partial.n_available.eq(1).all()
    assert partial.population_risk_mean.isna().all() and partial.population_risk_ci95_high.isna().all()
    assert partial.population_risk_mean_available.notna().all()
    errors = read_frame(tmp_path/"trajectory_error_summary.csv")
    assert errors[(errors.batch_size == 32) & (errors.learning_rate == .002)].risk_rmse_mean.isna().all()
    contrasts = read_frame(tmp_path/"paired_beta_contrasts.csv")
    assert contrasts[(contrasts.batch_size == 32) & (contrasts.learning_rate == .002)]["mean"].isna().all()


def test_pilot_gate_checks_config_and_projected_cost(tmp_path):
    study = Study(tiny_spec())
    path = tmp_path/"pilot_complete.json"
    path.write_text(json.dumps(dict(study_fingerprint="wrong", projected_sgd_seconds=1)))
    with pytest.raises(ValueError, match="different settings"):
        require_pilot(study, tmp_path)
    path.write_text(json.dumps(dict(study_fingerprint=study.fingerprint, projected_sgd_seconds=1e9)))
    with pytest.raises(ValueError, match="runtime budget"):
        require_pilot(study, tmp_path)


def test_plotting_uses_saved_tables_without_simulation(small_study, monkeypatch):
    from scripts.plot_sgd_spectral import plot_study
    from scripts import sgd_spectral_study as module
    study, output = small_study
    # Compact synthetic timing tables; simulation results above are real.
    pd.DataFrame([dict(d=4, batch_size=b, median_seconds_per_update=.001) for b in (8,32)]).to_csv(output/"pilot_summary.csv", index=False)
    pd.DataFrame([dict(protocol=p, d=4, sgd_seconds=.1, projected_sgd_seconds=.1) for p in ("fixed_time","fixed_budget")]).to_csv(output/"runtime_actual_vs_pilot.csv", index=False)
    monkeypatch.setattr(module, "solve_minibatch_sgd", lambda *a, **k: pytest.fail("plotting simulated"))
    monkeypatch.setattr(module, "gf_solve", lambda *a, **k: pytest.fail("plotting integrated GF"))
    plot_study(study, output)
    for name in ("fixed_budget_curves_linear.png", "fixed_time_endpoints_gap_to_floor.pdf", "stability_counts_step_8.png"):
        assert (output/"figures"/name).stat().st_size > 1000
