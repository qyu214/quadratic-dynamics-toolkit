"""Independent arithmetic and provenance checks of the fixed-N SGD study.

Run from the repository root after the study has completed. Does not run SGD.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.experiment_config import SimulationConfig
from src.sgd import batch_seed_sequences
from src.sgd_experiments import initial_state


ROOT = Path.cwd()
OUT = ROOT / "results/fixed_budget_primary_20261211"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path,
                    default=ROOT / "results/submission_validation/final_scope")
AUDIT = parser.parse_args().output
AUDIT.mkdir(parents=True, exist_ok=True)
spec = json.loads((OUT / "config.json").read_text())
meta = json.loads((OUT / "metadata.json").read_text())
frozen = json.loads((OUT / "frozen_selection.json").read_text())
assert meta["status"] == "complete"
assert spec == json.loads((ROOT / "configs/fixed_budget_primary.json").read_text())
assert spec["model"] == dict(d=64, r=32, rs=16, alpha=.35, beta=.35,
                           delta=.05, initialization_std="paper",
                           bias_initialization="normal", risk_evaluator="auto")
assert spec["sample_budget"] == 65536 and spec["batch_size"] == 128
expected_rates = [.001, .002, .004, .008, .0125, .02, .03, .04, .045,
                  .05, .055, .06, .065, .07, .075, .08, .09, .1]
assert spec["main_rates"] == expected_rates
assert frozen["validation_rates"] == [.03, .04, .045, .05, .055, .06, .065, .07]

endpoints = pd.read_csv(OUT / "endpoints.csv")
executions = pd.read_csv(OUT / "executions.csv")
summary = pd.read_csv(OUT / "summary.csv")
paired = pd.read_csv(OUT / "paired_validation.csv")
seed_roots = [spec[stage][key] for stage in ("main", "validation", "runtime_probe")
              for key in ("init_seed", "data_seed")]
assert len(set(seed_roots)) == 6
assert not endpoints.duplicated(["stage", "learning_rate", "replicate"]).any()
assert endpoints.steps_planned.eq(512).all()
assert endpoints.sample_budget.eq(65536).all()
assert len(endpoints) == len(executions) == 832


def near(frame, rate):
    return frame[np.isclose(frame.learning_rate, rate, rtol=1e-14, atol=0)]


def interval(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return [np.nan] * 3
    mean = float(values.mean())
    half = float(t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values)))
    return [mean, mean-half, mean+half]


stage_counts = {}
raw_endpoint_matches = 0
failed_prefix_matches = 0
raw_rows = 0
independent_hashes = {}
for stage in ("main", "validation"):
    rates = spec["main_rates"] if stage == "main" else frozen["validation_rates"]
    rows = endpoints[endpoints.stage == stage]
    assert len(rows) == len(rates)*32
    assert rows.groupby("learning_rate").size().eq(32).all()
    assert len(rows.learning_rate.unique()) == len(rates)
    assert rows.groupby("replicate").initial_state_sha256.nunique().eq(1).all()
    assert rows.groupby("replicate").data_seed_sequence.nunique().eq(1).all()
    assert rows.groupby("replicate").noise_seed_sequence.nunique().eq(1).all()
    cfg = SimulationConfig(**{**spec["model"], "seed": spec[stage]["init_seed"]})
    hashes = set()
    for rep in range(32):
        W, b, initialization = initial_state(cfg, rep)
        digest = hashlib.sha256(W.tobytes()+np.float64(b).tobytes()).hexdigest()
        selected = rows[rows.replicate == rep]
        assert selected.initial_state_sha256.eq(digest).all()
        assert all(json.loads(s) == initialization for s in selected.initial_seed_sequence)
        data, noise = batch_seed_sequences(spec[stage]["data_seed"], 64, 16, rep)
        assert all(json.loads(s) == data for s in selected.data_seed_sequence)
        assert all(json.loads(s) == noise for s in selected.noise_seed_sequence)
        hashes.add(digest)
    assert len(hashes) == 32
    independent_hashes[stage] = hashes
    for rate in rates:
        group = near(rows, rate)
        assert set(group.replicate) == set(range(32))
        saved_summary = near(summary[summary.stage == stage], rate).iloc[0]
        stats = interval(group.population_risk)
        np.testing.assert_allclose(saved_summary[["mean_risk", "ci_low", "ci_high"]].astype(float),
                                   stats, rtol=1e-13, atol=1e-15, equal_nan=True)
        assert int(saved_summary.n_nonfinite) == group.status.eq("nonfinite").sum()
        assert int(saved_summary.n_exploding_finite) == group.status.eq("exploding_finite").sum()
        assert int(saved_summary.n_completed) == np.isfinite(group.population_risk).sum()
        np.testing.assert_allclose(saved_summary.mean_gap, stats[0]-group.rank_floor.iloc[0],
                                   rtol=1e-13, atol=1e-15, equal_nan=True)
        assert (group.population_risk.dropna() >= group.rank_floor.iloc[0]-1e-12).all()
    paths = sorted((OUT/stage).glob("trajectories_*.csv.gz"))
    assert len(paths) == len(rates)
    for path in paths:
        raw = pd.read_csv(path)
        raw_rows += len(raw)
        assert raw.stage.eq(stage).all()
        assert np.isfinite(raw.population_risk).all()
        assert not raw.duplicated(["replicate", "step"]).any()
        assert raw.samples.eq(raw.step*128).all()
        rate = float(raw.learning_rate.iloc[0])
        for rep, trajectory in raw.groupby("replicate"):
            endpoint = near(rows[rows.replicate == rep], rate).iloc[0]
            execution = near(executions[(executions.stage == stage) & (executions.replicate == rep)], rate).iloc[0]
            trajectory = trajectory.sort_values("step")
            assert trajectory.step.iloc[0] == 0
            assert trajectory.step.iloc[-1] == endpoint.last_finite_step == execution.last_finite_step
            np.testing.assert_allclose(trajectory.population_risk.iloc[0], endpoint.initial_risk,
                                       rtol=1e-13, atol=1e-15)
            assert trajectory.initial_state_sha256.eq(endpoint.initial_state_sha256).all()
            assert trajectory.data_seed_sequence.eq(endpoint.data_seed_sequence).all()
            assert np.all(np.diff(trajectory.peak_risk) >= 0)
            np.testing.assert_allclose(trajectory.peak_risk.iloc[-1], endpoint.peak_risk, rtol=1e-13)
            if endpoint.status == "nonfinite":
                assert np.isnan(endpoint.population_risk)
                assert endpoint.failure_step == execution.failure_step == endpoint.last_finite_step+1
                assert isinstance(endpoint.error, str) and endpoint.error == execution.error
                assert 0 < endpoint.failure_step <= 512
                failed_prefix_matches += 1
            else:
                assert endpoint.last_finite_step == 512
                assert pd.isna(endpoint.failure_step) and pd.isna(execution.failure_step)
                np.testing.assert_allclose(trajectory.population_risk.iloc[-1], endpoint.population_risk,
                                           rtol=1e-13, atol=1e-15)
                assert endpoint.status == ("exploding_finite" if endpoint.peak_risk >
                       spec["explosion_factor"]*max(1, endpoint.initial_risk) else "stable_observed")
                raw_endpoint_matches += 1
    stage_counts[stage] = dict(rates=len(rates), replicates=32, runs=len(rows),
                              nonfinite=int(rows.status.eq("nonfinite").sum()),
                              finite_excursions=int(rows.status.eq("exploding_finite").sum()))

assert independent_hashes["main"].isdisjoint(independent_hashes["validation"])
main = summary[summary.stage == "main"]
complete = main[main.n_completed == 32].sort_values(["mean_risk", "learning_rate"])
assert np.isclose(frozen["selected_rate"], complete.learning_rate.iloc[0], atol=0, rtol=1e-14)
assert near(main, .1).n_nonfinite.iloc[0] == 32
assert near(main, .1).mean_risk.isna().all()
validation = endpoints[endpoints.stage == "validation"]
reference = near(validation, frozen["selected_rate"]).set_index("replicate").population_risk
for _, row in paired.iterrows():
    difference = near(validation, row.comparison_rate).set_index("replicate").population_risk-reference
    np.testing.assert_allclose(row[["mean_difference", "ci_low", "ci_high"]].astype(float),
                               interval(difference), rtol=1e-12, atol=1e-15, equal_nan=True)
    assert row.n == 32 and row.n_paired == np.isfinite(difference).sum()
assert len(paired) == len(frozen["validation_rates"])

source_checks = {}
execution_snapshots = {}
for name, expected in meta["source_sha256"].items():
    path = Path(name)
    # The producer records its own __file__ as an absolute source path.
    # Resolve that one entry inside this checkout so the audit also works
    # after extracting the standalone source archive elsewhere.
    if path.is_absolute():
        assert path.name == "fixed_budget_primary.py" and path.parent.name == "scripts"
        path = ROOT / "scripts" / path.name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        relative = path.relative_to(ROOT) if path.is_absolute() else path
        snapshot = OUT / "execution_sources" / relative
        assert snapshot.is_file(), name
        actual = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        execution_snapshots[str(relative)] = str(snapshot.relative_to(ROOT))
    assert actual == expected, name
    source_checks[str(path.relative_to(ROOT) if path.is_absolute() else path)] = actual
assert all(meta["thread_environment"][name] == "1" for name in meta["thread_environment"])
assert meta["scientific_trajectories"] == 832 and meta["timing_trajectories"] == 2
assert meta["nonfinite_trajectories"] == failed_prefix_matches
plot_meta = json.loads((OUT / "figures/plot_metadata.json").read_text())
assert hashlib.sha256((ROOT / "scripts/plot_fixed_budget_primary.py").read_bytes()).hexdigest() == plot_meta["source_sha256"]
for name, expected in plot_meta["data_sha256"].items():
    assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == expected
record = dict(status="passed", checked_utc=datetime.now(timezone.utc).isoformat(),
              fixed_model=spec["model"], sample_budget=65536, updates=512,
              stage_counts=stage_counts, saved_raw_rows=raw_rows,
              raw_endpoint_matches=raw_endpoint_matches, failed_prefix_matches=failed_prefix_matches,
              independent_initial_states=64, separate_seed_roots=6,
              paired_across_rates=True, all_summary_intervals_recomputed=True,
              all_paired_intervals_recomputed=True, no_survivor_only_means=True,
              finite_excursions_included_in_means=True, selected_rate=frozen["selected_rate"],
              source_hashes_matched=source_checks,
              execution_source_snapshots=execution_snapshots,
              report_plot_source_and_data_hashes_matched=True,
              scope="Current fixed-N computation; does not authenticate unavailable December 3 raw files.")
(AUDIT / "audit.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
print(json.dumps({k:v for k,v in record.items() if k != "source_hashes_matched"}, indent=2))
