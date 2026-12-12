"""Guard the scientific reuse and pairing used by the final GF study."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from scripts.final_gradient_flow import import_source, initialization_table, paired_contrasts, run
from src.comparison import summarize_results
from src.experiment_config import Condition, ExperimentConfig, SimulationConfig
from src.experiments import _run_replicate


def test_reuse_requires_matching_teacher_rank_and_complete_time_grid(tmp_path):
    config = SimulationConfig(d=8, r=4, rs=2, time_max=.1, n_time_points=3, replicates=1)
    old = ExperimentConfig("old", (Condition("old", config),))
    rows, _ = _run_replicate((old.study_id, old.conditions[0], 0))
    (tmp_path/"resolved_config.json").write_text(json.dumps(old.to_dict()))
    pd.DataFrame(rows).to_csv(tmp_path/"trajectories.csv", index=False)
    target = ExperimentConfig("new", (Condition("new", replace(config, replicates=3)),))
    imported = import_source(tmp_path, target)
    assert len(imported) == 1
    assert next(iter(imported.values()))[0].study_id.unique().tolist() == ["new"]
    wrong_rank = ExperimentConfig("new", (Condition("new", replace(config, r=8)),))
    assert import_source(tmp_path, wrong_rank) == {}
    pd.DataFrame(rows[:-1]).to_csv(tmp_path/"trajectories.csv", index=False)
    with pytest.raises(ValueError, match="Time grid mismatch"):
        import_source(tmp_path, target)


def test_reuse_aligns_roundoff_before_grouping_and_rejects_changed_data(tmp_path):
    cfg = SimulationConfig(d=8, r=4, rs=2, time_max=.1, n_time_points=5, replicates=2)
    condition = Condition("a", cfg)
    experiment = ExperimentConfig("study", (condition,))
    (tmp_path / "resolved_config.json").write_text(json.dumps(experiment.to_dict()))
    path = tmp_path / "trajectories.csv"
    first, second = [pd.DataFrame(_run_replicate(("study", condition, rep))[0]) for rep in (0, 1)]
    first.loc[1, "time"] = np.nextafter(first.loc[1, "time"], np.inf)
    first["rank_floor"] = np.nextafter(first.rank_floor, np.inf)
    first.to_csv(path, index=False)
    imported, _ = import_source(tmp_path, experiment)[cfg.condition_id, 0]
    summary, _ = summarize_results(pd.concat([imported, second]))
    np.testing.assert_array_equal(summary.time, cfg.build_times())
    assert summary.n.eq(2).all()

    for bad_time in (0., cfg.build_times()[1] + 1e-9):
        altered = first.copy()
        altered.loc[1, "time"] = bad_time
        altered.to_csv(path, index=False)
        with pytest.raises(ValueError, match="Time grid mismatch"):
            import_source(tmp_path, experiment)
    first.loc[0, "seed_sequence"] = "[0, 8, 2, 0]"
    first.to_csv(path, index=False)
    with pytest.raises(ValueError, match="seed sequence"):
        import_source(tmp_path, experiment)


def test_initializations_pair_beta_without_claiming_width_pairing():
    config = SimulationConfig(d=8, r=4, rs=2, replicates=2)
    experiment = ExperimentConfig("check", (
        Condition("a", config), Condition("b", replace(config, beta=.6)),
        Condition("c", replace(config, rs=4))))
    table = initialization_table(experiment)
    for rep in (0, 1):
        matched = table[(table.rs == 2) & (table.replicate == rep)]
        assert matched.W0_sha256.nunique() == 1
        assert matched.b0.nunique() == 1
    assert table.W_entry_sd.nunique() == 1
    assert table.W_entry_sd.iloc[0] == 8**(-.5)
    custom = Condition("custom", replace(config, initialization_std=.1))
    assert initialization_table(ExperimentConfig("check", (custom,))).W_entry_sd.eq(.1).all()


def test_paired_uncertainty_uses_seed_differences():
    rows = [dict(rs=32, time=80., replicate=rep, beta=beta,
                 population_risk=base+beta)
            for rep, base in enumerate((1., 10., 100., 1000.)) for beta in (.1, .35, .6)]
    result = paired_contrasts(pd.DataFrame(rows))
    assert (result.n == 4).all()
    np.testing.assert_allclose(result.mean_difference, [.25, .25, .5], atol=1e-12)
    np.testing.assert_allclose(result.mcse_difference, 0, atol=1e-12)


def test_all_failed_runs_are_recorded_without_complete_case_summary(tmp_path, monkeypatch):
    config = SimulationConfig(d=8, r=4, rs=2, time_max=.1, n_time_points=3, replicates=2)
    experiment = ExperimentConfig("failed", (Condition("failed", config),))
    config_file = tmp_path/"config.json"
    config_file.write_text(json.dumps(experiment.to_dict()))

    def fail(_job):
        raise RuntimeError("Synthetic solver failure")

    monkeypatch.setattr("scripts.final_gradient_flow._run_replicate", fail)
    output = tmp_path/"failed_run"
    with pytest.raises(RuntimeError, match="refusing a complete-case scientific summary"):
        run(config_file, output)
    metadata = json.loads((output/"metadata.json").read_text())
    failures = json.loads((output/"failures.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["failed_trajectories"] == 2
    assert metadata["successful_trajectories"] == 0
    assert [row["replicate"] for row in failures] == [0, 1]
    assert all(row["error"] == "RuntimeError: Synthetic solver failure" for row in failures)
    diagnostics = pd.read_csv(output/"solver_diagnostics.csv")
    assert diagnostics.status.tolist() == ["failed", "failed"]
    assert not (output/"summary.csv").exists()
    assert not (output/"endpoints.csv").exists()
