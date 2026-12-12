import copy
import json

import numpy as np
import pandas as pd
import pytest

from scripts.course_demo import resolve, run
from src.comparison import read_result_csv
from src.dgps import make_diagonal_spectrum
from src.metrics import rank_risk_floor
from src.risk import population_risk
from src.sgd import solve_minibatch_sgd
from src.sgd_experiments import initial_state


def spec():
    return dict(study_id="course_test", model=dict(d=4, r=3, rs=2, alpha=.35, beta=.35,
                replicates=2, seed=607), learning_rates=[.001, .002, .004],
                batch_size=8, sample_budget=128, save_every=4, sgd_seed=90210, noise_std=0.)


def test_equal_budgets_replay_pairing_and_dense_endpoint(tmp_path):
    first = run(spec(), tmp_path / "first")
    config = json.loads((first / "config.json").read_text())
    second = run(config, tmp_path / "replay")
    a, b = [read_result_csv(p / "trajectories.csv") for p in (first, second)]
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    ends = a[a.samples_processed == 128]
    assert len(ends) == 6 and ends.step.eq(16).all()
    np.testing.assert_allclose(sorted(ends.time.unique()), [.016, .032, .064])
    assert a.groupby("replicate").initial_state_sha256.nunique().eq(1).all()
    assert a.groupby("replicate").data_seed_sequence.nunique().eq(1).all()
    assert a[a.time == 0].groupby("replicate").population_risk.nunique().eq(1).all()
    assert a[a.time == 0].initial_state_sha256.nunique() == 2
    for experiment in resolve(config):
        cfg, scfg = experiment.model, experiment.conditions[0].config
        lam, teacher = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
        for rep in range(cfg.replicates):
            w, bias, _ = initial_state(cfg, rep)
            path = solve_minibatch_sgd(w, bias, lam, teacher, scfg, delta=cfg.delta, replicate=rep)
            dense, _ = population_risk(path.final_W, path.final_b, lam, teacher, evaluator="dense")
            saved = ends[(ends.replicate == rep) & (ends.learning_rate == scfg.learning_rate)]
            np.testing.assert_allclose(saved.population_risk.iloc[0], dense, rtol=1e-12, atol=1e-13)
    summary = pd.read_csv(first / "endpoints.csv")
    assert len(summary) == 3 and summary.n.eq(2).all()
    floor = rank_risk_floor(4, .35, .35, 2, 3)
    np.testing.assert_allclose(summary.ci95_gap_low, summary.ci95_low - floor)
    metadata = json.loads((first / "metadata.json").read_text())
    assert metadata["status"] == "complete" and metadata["updates_per_run"] == 16
    assert metadata["total_sgd_samples_across_candidates_and_replicates"] == 768
    assert (first / "figures/endpoint_comparison.png").stat().st_size > 1000
    with pytest.raises(FileExistsError):
        run(config, first)


@pytest.mark.parametrize("change", [dict(sample_budget=129), dict(learning_rates=[.001, .001]),
    dict(learning_rates=[]), dict(batch_size=0), dict(save_every=False),
    dict(learning_rates=[float("nan")]), dict(unknown=1)])
def test_invalid_budget_or_candidates_do_not_create_outputs(tmp_path, change):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run({**spec(), **change}, output)
    assert not output.exists()


def test_one_replicate_has_no_fabricated_uncertainty(tmp_path):
    config = copy.deepcopy(spec())
    config["model"]["replicates"] = 1
    output = run(config, tmp_path / "one")
    ends = pd.read_csv(output / "endpoints.csv")
    assert ends.ci95_gap_low.isna().all() and ends.ci95_gap_high.isna().all()


def test_failure_is_recorded_without_partial_success(tmp_path, monkeypatch):
    from src.sgd import SGDStabilityError
    def fail(*args, **kwargs):
        raise SGDStabilityError(3, "forced test failure")
    monkeypatch.setattr("scripts.course_demo.simulate_sgd_experiment", fail)
    output = tmp_path / "failed"
    with pytest.raises(SGDStabilityError):
        run(spec(), output)
    assert json.loads((output / "metadata.json").read_text())["status"] == "failed"
    assert not (output / "endpoints.csv").exists()
