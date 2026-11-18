import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from src import optimizer_gf
from src.dgps import make_diagonal_spectrum
from src.optimizer_experiments import run_experiment, validate


def spec():
    return {
        "model": {"d": 7, "r": 5, "rs": 2, "seed": 413, "replicates": 3},
        "protocol": "samples", "budget": 12, "save_every": 2, "data_seed": 582,
        "gf_reference": {"enabled": True, "time_max": .11, "points": 5, "delta": .2},
        "optimizers": [
            {"label": "joint", "algorithm": "sgd", "batch_size": 3, "lr": .012, "bias_lr": .024},
            {"label": "balanced", "algorithm": "sgd", "batch_size": 3, "lr": .012,
             "bias_lr": .024, "bias_initialization": "balanced"},
            {"label": "exact", "algorithm": "sgd", "batch_size": 2, "lr": .012, "centering_mode": "exact_centering"},
            {"label": "oracle", "algorithm": "sgd", "batch_size": 2, "lr": .012, "centering_mode": "oracle_recentered"},
            {"label": "muon", "algorithm": "muon", "batch_size": 3, "centering_mode": "exact_centering"},
            {"label": "momentum", "algorithm": "momentum", "batch_size": 6, "centering_mode": "oracle_recentered"},
        ],
    }


def table(output, name):
    path = output / (name + ".csv")
    columns = pd.read_csv(path).select_dtypes("float").columns
    return pd.read_csv(path, converters={key: lambda s: float(s) if s else np.nan for key in columns})


def test_paired_bundle_deduplicated_grids_intervals_and_replay(tmp_path, monkeypatch):
    config = spec()
    times_seen = []
    solve = optimizer_gf.solve_reference
    lam, teacher = make_diagonal_spectrum(7, .35, .35, 5)

    def observe(W, b, actual_lam, actual_teacher, times, **settings):
        np.testing.assert_array_equal(lam, actual_lam)
        np.testing.assert_array_equal(teacher, actual_teacher)
        if b is None:
            times_seen.append(times.copy())
        return solve(W, b, actual_lam, actual_teacher, times, **settings)

    monkeypatch.setattr(optimizer_gf, "solve_reference", observe)
    out = run_experiment(config, tmp_path / "original")
    gf_meta = json.loads((out / "metadata.json").read_text())["gf_reference"]
    assert gf_meta["teacher_diagonal_sha256"] == sha256(teacher.tobytes()).hexdigest()
    assert gf_meta["covariance_diagonal_sha256"] == sha256(lam.tobytes()).hexdigest()
    assert (gf_meta["status"], gf_meta["integrations"], gf_meta["failed_runs"]) == ("complete", 9, 0)
    expected_times = np.union1d(np.arange(0, 7, 2) * (.012 / 2), np.linspace(0., .11, 5))
    assert len(times_seen) == 3
    for actual in times_seen:
        np.testing.assert_array_equal(actual, expected_times)

    runs = table(out, "gf_runs")
    source = table(out, "runs")
    provenance = ["label", "replicate", "initial_seed_sequence", "initial_state_sha256", "initial_weight_sha256"]
    pd.testing.assert_frame_equal(runs[provenance], source[provenance])
    assert runs.groupby("replicate").initial_weight_sha256.nunique().eq(1).all()
    assert runs[runs.field == "centered"].groupby("replicate").reference_id.nunique().eq(1).all()
    assert runs[runs.field == "joint"].bias_speed.eq(4).all()
    assert runs[runs.field == "centered"].bias_speed.isna().all()
    raw = table(out, "gf_trajectories")
    initial_metrics = ["label", "replicate", "rank_floor", "population_risk", "feature_risk",
                       "bias_mismatch", "bias_risk", "gap_to_floor"]
    initial = raw[raw.gf_time == 0][initial_metrics].set_index(["label", "replicate"]).sort_index()
    original = table(out, "trajectories").query("step == 0")[initial_metrics].set_index(["label", "replicate"]).sort_index()
    pd.testing.assert_frame_equal(initial, original, check_exact=True)
    np.testing.assert_array_equal(raw.gap_to_floor, raw.population_risk - raw.rank_floor)
    structural = raw[raw.field == "centered"]
    assert structural.bias_risk.eq(0).all() and structural.bias_mismatch.eq(0).all()
    per_arm = {label: g.population_risk.to_numpy() for label, g in structural.groupby("label")}
    np.testing.assert_array_equal(per_arm["exact"], per_arm["oracle"])
    np.testing.assert_array_equal(per_arm["muon"], per_arm["momentum"])
    assert raw[raw.clock == "reference_time"][["step", "samples"]].isna().all().all()
    mapped = raw[raw.clock == "sgd_time"]
    np.testing.assert_array_equal(mapped.gf_time, mapped.step * (.012/2))
    batch = {arm["label"]: arm["batch_size"] for arm in config["optimizers"]}
    np.testing.assert_array_equal(mapped.samples, mapped.step * mapped.label.map(batch))

    summary = table(out, "gf_summary")
    point = summary.query("label == 'muon'").iloc[-1]
    values = raw.query("label == 'muon' and point == @point.point").feature_risk
    half = student_t.ppf(.975, 2) * values.std() / np.sqrt(3)
    assert point.n_available == point.n_planned == 3
    np.testing.assert_allclose([point.feature_risk_mean, point.feature_risk_low, point.feature_risk_high],
                               [values.mean(), values.mean()-half, values.mean()+half], rtol=2e-14)
    replay = run_experiment(json.loads((out / "resolved_config.json").read_text()), tmp_path / "replay")
    for name in ("gf_trajectories.csv", "gf_runs.csv", "gf_summary.csv"):
        assert (replay / name).read_bytes() == (out / name).read_bytes()


def test_optional_solve_failure_preserves_optimizer_and_cohort(tmp_path, monkeypatch):
    config = spec()
    config["optimizers"] = [config["optimizers"][0], config["optimizers"][2]]
    solve = optimizer_gf.solve_reference
    failed = False

    def once(W, b, *args, **kwargs):
        nonlocal failed
        if not failed and b is not None:
            failed = True
            raise RuntimeError("integration step limit")
        return solve(W, b, *args, **kwargs)

    monkeypatch.setattr(optimizer_gf, "solve_reference", once)
    out = run_experiment(config, tmp_path / "partial")
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["status"] == "complete" and meta["gf_reference"]["status"] == "partial"
    assert meta["gf_reference"]["failed_runs"] == 1
    failures = table(out, "gf_runs").query("status == 'failed'")
    assert len(failures) == 1 and failures.iloc[0].error == "integration step limit"
    assert failures.iloc[0].saved_points == 0 < failures.iloc[0].planned_points
    summary = table(out, "gf_summary")
    partial = summary[summary.label == "joint"]
    assert partial.n_available.eq(2).all() and partial.n_planned.eq(3).all()
    assert partial.population_risk_mean.isna().all()
    complete = summary[summary.label == "exact"]
    assert complete.n_available.eq(3).all() and complete.population_risk_low.notna().all()
    assert len(table(out, "runs")) == 6


@pytest.mark.parametrize("settings", [
    {"enabled": 1}, {"rtol": 1e-19}, {"points": 1}, {"time_max": 0},
    {"delta": np.nan}, {"atol": -2}, {"max_internal_steps": False}, {"misspelled": 1}, None,
])
def test_reference_config_validation(settings):
    with pytest.raises(ValueError, match="gf_reference"):
        validate({**spec(), "gf_reference": settings})


def test_omitted_and_disabled_keep_original_format_and_trajectories(tmp_path, monkeypatch):
    config = spec()
    config["model"]["replicates"] = 1
    config["optimizers"] = [config["optimizers"][0]]
    enabled = run_experiment(config, tmp_path / "enabled")
    monkeypatch.setattr(optimizer_gf, "solve_reference", lambda *a, **kw: pytest.fail("unexpected solve"))
    for name, options in (("old", {}), ("off", {"gf_reference": {"enabled": False}})):
        disabled = {k: v for k, v in config.items() if k != "gf_reference"}
        disabled.update(options)
        out = run_experiment(disabled, tmp_path / name)
        assert not list(out.glob("gf_*.csv"))
        assert "gf_reference" not in json.loads((out / "metadata.json").read_text())
        for table_name in ("trajectories", "runs"):
            pd.testing.assert_frame_equal(table(out, table_name).drop(columns="elapsed_seconds"),
                                          table(enabled, table_name).drop(columns="elapsed_seconds"), check_exact=True)


def test_shared_step_limit_preserves_completed_shorter_paths_and_sampled_prefix(tmp_path):
    config = spec()
    config["model"]["replicates"] = 1
    # Same population field and initial state, far apart in toolkit time.
    config["optimizers"] = [
        {"label": label, "algorithm": "sgd", "batch_size": 2, "lr": rate, "centering_mode": "exact_centering"}
        for label, rate in (("short", 1e-6), ("long", 1.))
    ]
    config["gf_reference"]["max_internal_steps"] = 1
    out = run_experiment(config, tmp_path / "limited")
    meta = json.loads((out / "metadata.json").read_text())["gf_reference"]
    assert meta["status"] == "partial" and meta["integrations"] == 1
    runs = table(out, "gf_runs").set_index("label")
    assert runs.loc["short", "reference_id"] == runs.loc["long", "reference_id"]
    assert runs.loc["short", "status"] == "complete"
    assert runs.loc["short", "saved_points"] == runs.loc["short", "planned_points"] == 4
    assert runs.loc["long", "status"] == "failed" and "limit" in runs.loc["long", "error"]
    assert runs.loc["long", "saved_points"] == 1 < runs.loc["long", "planned_points"]
    observed = table(out, "gf_trajectories")
    np.testing.assert_array_equal(observed.groupby("label").size().sort_index(),
                                  runs.saved_points.sort_index())
    summary = table(out, "gf_summary")
    unfinished = summary[summary.label == "long"]
    assert unfinished.iloc[0].n_available == 1
    assert unfinished.iloc[1:].n_available.eq(0).all()
    assert unfinished.iloc[1:].population_risk_mean.isna().all()
