"""Small end-to-end checks for the bounded SGD reliability study."""
import csv
import io
import json
from time import perf_counter

import pandas as pd
import pytest

from scripts import reliable_rate_pilot as pilot
from src.optimizer_experiments import run_experiment


def test_design_matches_historical_comparison_and_stays_bounded():
    plan = pilot.study_plan()
    assert plan["path_cap"] == 630
    for case, expected in (("isotropic16", .016), ("colored32", .011313708498984757)):
        condition = plan["conditions"][case]
        assert condition["previous_optimum"] == expected
        assert expected in condition["rates"]
        cfg = pilot.explorer_settings(condition, [expected], "screen")
        settings = cfg["optimizers"][0]
        assert cfg["budget"] == 256 and settings["batch_size"] == cfg["save_every"] == 1
        assert settings["lr"] == expected and settings["bias_lr"] == expected * 20
        assert cfg["model"]["initialization_std"] == "paper" and cfg["model"]["bias_initialization"] == "normal"


def test_freeze_distinct_objectives_and_unqualified_diagnostic():
    rows = [
        dict(lr=.001, qualifies=True, mean_risk=1., success_fraction=1.),
        dict(lr=.01, qualifies=False, mean_risk=.6, success_fraction=.6),
        dict(lr=.02, qualifies=True, mean_risk=.8, success_fraction=1.),
        dict(lr=.05, qualifies=False, mean_risk=None, success_fraction=.1),
    ]
    selection = pilot.screen_choices(rows, .001)
    assert selection["boundary"]["reentry"]
    assert selection["roles"] == dict(previous_optimum=.001, risk_optimum=.01,
                                      reliable_candidate=.02, higher_neighbor=.05)
    for row in rows:
        row.update(qualifies=False, mean_risk=None)
    rows[-1]["success_fraction"] = .75
    point_only = pilot.screen_choices(rows, .001)
    assert point_only["highest_observed_fraction_at_target"] == .05
    assert point_only["roles"]["diagnostic_only"] == .05
    for row in rows:
        row["success_fraction"] *= .5
    selection = pilot.screen_choices(rows, .001)
    assert selection["highest_observed_fraction_at_target"] is None
    assert selection["roles"]["risk_optimum"] is None and selection["roles"]["reliable_candidate"] is None
    assert selection["roles"]["diagnostic_only"] == .02 and selection["roles"]["higher_neighbor"] == .05


def test_recorded_risk_prefix_matches_regular_explorer(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "BUDGET", 8)
    monkeypatch.setitem(pilot.SPLITS, "screen", (81, 82, 2))
    spec = {"model": {"d": 8, "r": 4, "rs": 2}}
    f = io.StringIO()
    writer = csv.writer(f)
    writer.writerow(pilot.RAW_COLUMNS)
    runs, summaries = pilot.measure(tmp_path, "small", spec, "screen", [.002, 1e20], writer, perf_counter()+30)
    saved = pd.read_csv(io.StringIO(f.getvalue()), converters={"population_risk": float})
    resolved = json.loads((tmp_path/"small-screen.json").read_text())
    truth = run_experiment(resolved, tmp_path/"reference")
    raw = pd.read_csv(truth/"trajectories.csv", converters={"population_risk": float})
    labels = {entry["lr"]: entry["label"] for entry in resolved["optimizers"]}
    for row in runs:
        recorded = saved[(saved.lr == row["lr"]) & (saved.replicate == row["replicate"])]
        reference = raw[(raw.label == labels[row["lr"]]) & (raw.replicate == row["replicate"])]
        assert list(recorded.step) == list(reference.step) == list(range(row["last_finite_step"]+1))
        assert list(recorded.population_risk) == list(reference.population_risk)
        assert row["failure_step"] == (None if row["complete"] else row["last_finite_step"]+1)
    assert summaries[0]["n_completed"] == 2 and summaries[1]["n_nonfinite"] == 2


def test_paired_differences_ignore_missing_endpoints_only_for_endpoint_availability(monkeypatch):
    monkeypatch.setitem(pilot.SPLITS, "heldout", (83, 84, 3))
    rows = []
    for rate, success, risk in ((.01,[True,True,False],[1.,2.,3.]), (.02,[True,False,True],[.8,None,.5])):
        for rep, (ok, value) in enumerate(zip(success, risk)):
            rows.append(dict(lr=rate, replicate=rep, success=ok, terminal_risk=value,
                             initial_state_sha256=str(rep), data_seed_sequence=str(rep), noise_seed_sequence=str(rep)))
    paths = pd.DataFrame(rows)
    pair, = pilot.paired_evaluation(paths, {"risk_optimum":.01, "reliable_candidate":.02, "other":None})
    assert pair["success_difference"] == 0 and pair["right_only_success"] == pair["left_only_success"] == 1
    assert pair["success_diff_low"] < 0 < pair["success_diff_high"]
    assert pair["n_complete_pairs"] == 2 and pd.isna(pair["risk_difference"])
    paths.loc[3, "initial_state_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Unpaired"):
        pilot.paired_evaluation(paths, {"risk_optimum":.01, "reliable_candidate":.02})
