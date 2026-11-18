from dataclasses import replace
import json
from math import log

import numpy as np
import pandas as pd
import pytest

from src.lr_tuner import Search, resolve, run_tuner, search_rates, threshold


def outcome(risk, bad=0):
    return dict(mean_risk=risk, n_unstable=bad, n=4)


def settings(**changes):
    return replace(Search(initial_low=1., initial_high=4., min_lr=1/128, max_lr=128.,
                          factor=2., max_candidates=15, stability_max_extra=0), **changes)


@pytest.mark.parametrize("minimum", [.2, 12.])
def test_expands_both_directions_and_refines_in_log_units(minimum):
    cfg = settings()
    def oracle(rate, reason):
        return outcome(1+log(rate/minimum)**2)
    result, history = search_rates(cfg, oracle)
    assert result["risk_status"] == "bracketed_observed"
    left, right = result["risk_bracket"]
    assert left < minimum < right
    assert right/left < 1.5
    assert result["best_lr"] < 1 if minimum < 1 else result["best_lr"] > 4
    assert "expand_risk_boundary" in {row["reason"] for row in history}
    assert len({row["lr"] for row in history}) == len(history) <= cfg.max_candidates


def test_independent_threshold_search_and_risk_refinement():
    cfg = settings(stability_max_extra=8)
    def oracle(rate, reason):
        # The empirical event starts far above the risk optimum.
        return outcome(2+log(rate/2.)**2, 2 if rate >= 32. else 0)
    result, history = search_rates(cfg, oracle)
    assert result["best_lr"] == 2.
    lo, hi = result["stability_bracket"]
    assert lo < 32 <= hi and hi/lo < 1.3
    assert result["stability_status"] == "bracketed_observed"
    assert result["n_tuning_rates"] <= cfg.max_candidates + cfg.stability_max_extra
    assert result["stability_probe_count"] == len([p for p in history if p["reason"] == "stability_probe"])


@pytest.mark.parametrize("objective,status", [
    (lambda lr: None, "no_complete_cohort"),
    (lambda lr: 1., "tied_on_grid"),
    (lambda lr: -log(lr), "unresolved_boundary"),
])
def test_tuning_cap_and_unresolved_minima(objective,status):
    result, _ = search_rates(settings(max_candidates=4), lambda lr,reason: outcome(objective(lr)))
    assert result["risk_status"] == status
    if status == "no_complete_cohort":
        assert result["best_lr"] is None


def test_hard_boundary_stability_reversal_and_failed_neighbor():
    cfg = settings(max_lr=4.)
    result, _ = search_rates(cfg, lambda lr, reason: outcome(1/lr))
    assert result["risk_status"] == "hard_boundary"
    assert result["stability_status"] == "right_censored" and result["stability_stop"] == "max_lr"
    points = {1:outcome(2), 2:outcome(None,4), 4:outcome(2)}
    assert threshold(points,.5) == ("nonmonotone", [1,2])
    result, _ = search_rates(settings(refinements=0),
                             lambda lr, reason: outcome(None,4) if lr>2 else outcome(1/lr))
    assert result["best_lr"] == 2 and result["risk_status"] == "failure_limited"


def small(algorithm="sgd"):
    return dict(model=dict(d=4, r=2, rs=2), optimizer=dict(algorithm=algorithm),
                sample_budget=12, batch_size=2, bias_lr_ratio=2.,
                tuning=dict(init_seed=100,data_seed=88,replicates=2),
                heldout=dict(init_seed=101,data_seed=89,replicates=3),
                search=dict(initial_low=.001,initial_high=.01,min_lr=.0001,max_lr=.04,
                            max_candidates=5,factor=2.,refinements=1,stability_max_extra=1))


@pytest.mark.parametrize("algorithm", ["sgd","momentum","polar","muon"])
def test_real_tuning_seed_separation_fixed_budget_and_replay(tmp_path, algorithm):
    cfg = small(algorithm)
    first = tmp_path/"first"
    result = run_tuner(cfg,first)
    assert result["best_lr"] is not None
    table = pd.read_csv(first/"candidates.csv")
    assert table.instability_high.between(0,1).all()
    assert table.risk_sd.notna().all()
    assert (table.bias_lr == 2*table.lr).all()
    states = {}
    for row in table.itertuples():
        runs = pd.read_csv(first/row.bundle/"runs.csv")
        assert runs.steps_planned.eq(6).all() and runs.samples_planned.eq(12).all()
        fingerprint = list(zip(runs.initial_state_sha256,runs.data_seed_sequence))
        assert states.setdefault(row.phase, fingerprint) == fingerprint
    assert set(states["tuning"]).isdisjoint(states["heldout"])
    selection = json.loads((first/"selection.json").read_text())
    assert "heldout" not in selection and selection["best_lr"] == result["best_lr"]
    paired = pd.read_csv(first/"paired_neighbors.csv")
    assert set(paired.phase) == {"heldout","tuning"}
    replay = run_tuner(json.loads((first/"config.json").read_text()),tmp_path/"replay")
    assert result == replay
    with pytest.raises(FileExistsError):
        run_tuner(cfg,first)


def test_failure_missing_endpoints_and_threshold_intervals(tmp_path):
    spec = small()
    spec.update(search=dict(initial_low=1e80,initial_high=1e100,min_lr=1e79,max_lr=1e101,
                            max_candidates=3,stability_max_extra=0))
    result = run_tuner(spec,tmp_path/"fail")
    assert result["best_lr"] is None and result["heldout"] is None
    assert result["stability_status"] == "left_censored"
    data = pd.read_csv(tmp_path/"fail/candidates.csv")
    assert data.mean_risk.isna().all() and data.n_unstable.eq(2).all()


@pytest.mark.parametrize("change", [
    dict(search=dict(initial_low=.2,initial_high=.1)), dict(sample_budget=11),
    dict(heldout=dict(init_seed=100)), dict(optimizer=dict(algorithm="momentum",bias_lr=.02)),
    dict(heldout_neighbors=1), dict(optimizer=dict(algorithm="momentum",lr=.01)),
    dict(model=dict(seed=12)), dict(tuning=dict(replicates=1)), dict(search=dict(stability_fraction=0)),
    dict(search=dict(max_candidates=2)), dict(search=dict(factor=1)), dict(search={"unknown":1})])
def test_validates_before_creating_output(tmp_path,change):
    spec = {**small(), **change}
    with pytest.raises(ValueError):
        run_tuner(spec,tmp_path/"invalid")
    assert not (tmp_path/"invalid").exists()


def test_role_namespaces_allow_one_seed_root_per_split():
    spec = small()
    spec["tuning"].update(init_seed=777, data_seed=777)
    spec["heldout"].update(init_seed=888, data_seed=888)
    assert resolve(spec)["tuning"]["data_seed"] == 777


def test_candidate_cap_reports_partial_refinement():
    config = settings(max_candidates=4)
    result, _ = search_rates(config, lambda rate, _: outcome(1 + log(rate / 2) ** 2))
    assert result["risk_status"] == "bracketed_observed"
    assert result["risk_stop"] == "candidate_cap"
    assert result["risk_refinements_completed"] == 0

@pytest.mark.parametrize("n", [2, 3, 6, 7, 8])
def test_wilson_intervals_include_zero_and_one_for_unanimous_outcomes(n):
    from src.lr_tuner import _wilson

    assert _wilson(0, n)[0] == 0.
    assert _wilson(n, n)[1] == 1.


def test_reversal_starting_at_smallest_rate_keeps_its_reason():
    result, _ = search_rates(
        settings(max_candidates=3),
        lambda lr, reason: outcome(1., bad=4 if lr == 1. else 0),
    )
    assert result["stability_bracket"] == [None, 1.]
    assert result["stability_status"] == "nonmonotone"
    assert result["stability_stop"] == "observed_reversal"


def test_finite_excursions_count_in_complete_terminal_risk(tmp_path):
    spec = small()
    spec.update(sample_budget=2, search=dict(initial_low=100., initial_high=400.,
                min_lr=100., max_lr=400., max_candidates=3, stability_max_extra=0))
    out = tmp_path / "excursions"
    result = run_tuner(spec, out)
    assert result["best_lr"] is not None
    candidates = pd.read_csv(out/"candidates.csv")
    for row in candidates.itertuples():
        assert row.n_completed == row.n and row.finite_exploding == row.n
        path = pd.read_csv(out/row.bundle/"trajectories.csv")
        terminal = path.loc[path.samples == 2, "population_risk"]
        assert row.mean_risk == pytest.approx(terminal.mean())

@pytest.mark.parametrize("linked", [True, False])
def test_resolved_replay_pins_model_and_optimizer_defaults(linked):
    spec = {"model": {"d": 8}, "optimizer": {"algorithm": "muon"}}
    if linked:
        spec["bias_lr_ratio"] = 20.
    cfg = resolve(spec)
    assert cfg["model"]["r"] == 8 and cfg["model"]["bias_initialization"] == "normal"
    assert cfg["optimizer"]["shape_scale"] == "original" and cfg["optimizer"]["ns_steps"] == 5
    assert ("bias_lr" in cfg["optimizer"]) == (not linked)
    assert resolve(cfg) == cfg
