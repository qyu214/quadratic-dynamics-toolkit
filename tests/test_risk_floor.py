import json
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import run_optimized_study
from src.metrics import rank_risk_floor, summarize_endpoints, summarize_trajectories
from src.simulation import simulate
from src.width_pilot_figures import summarize_width_trial


def test_rank_floor_is_same_beta_when_alpha_plus_beta_fixed():
    for rs in [8, 16]:
        observed = [rank_risk_floor(32, beta, 0.7-beta, rs)
                    for beta in [0.1,0.35,0.6]]
        assert np.allclose(observed, observed[0], atol=1e-14)


def test_rank_floor_monotone_in_width_and_zero_for_full_rank():
    f8 = rank_risk_floor(32, 0.1, 0.6, 8)
    f16 = rank_risk_floor(32, 0.1, 0.6, 16)
    f32 = rank_risk_floor(32, 0.1, 0.6, 32)
    assert 0 <= f32 < f16 < f8 < 1
    assert np.isclose(f32, 0)


def test_endpoints_use_last_time_and_interpolate(tmp_path):
    rows=[]
    for rep in range(3):
        for t,risk in [(0.,0.9), (5.,0.5), (15.,0.3), (20.,0.2)]:
            rows.append({'dimension':4,'alpha':0.6,'beta':0.1,
                         'student_width':2,'replicate':rep,'time':t,
                         'population_risk':risk+rep*0.01})
    source=tmp_path/'traj.csv';dest=tmp_path/'endpoints.csv'
    pd.DataFrame(rows).to_csv(source,index=False)
    out=summarize_endpoints(source,dest)
    assert len(out)==1 and int(out.iloc[0].n)==3
    assert np.isclose(out.iloc[0].mean_risk_at_t10, 0.41)
    assert np.isclose(out.iloc[0].mean_final_risk, 0.21)
    assert dest.exists()


def test_truncated_teacher_in_dense_optimized_and_older_csvs(tmp_path, monkeypatch):
    cfg = dict(study_id="rank_test", dimension=8, teacher_rank=2, student_widths=[2],
               covariance_exponents=[.35], teacher_exponent=.35, n_replicates=2,
               master_seed=17, time_max=10., n_time_points=4)
    config, source = tmp_path / "config.json", tmp_path / "trajectories.csv"
    config.write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, "argv", ["run_optimized_study", "--config", str(config),
                                    "--output", str(source)])
    run_optimized_study.main()
    optimized = pd.read_csv(source)
    dense = simulate(cfg)
    for frame in (optimized, dense):
        assert frame.teacher_rank.eq(2).all()
        _, curve, checkpoints = summarize_width_trial(frame, checkpoints=(10.,))
        assert curve.rank_floor.eq(0.).all() and checkpoints.rank_floor.eq(0.).all()

    # Old exports had only the run metadata alongside the CSV.
    dense.drop(columns="teacher_rank").to_csv(source, index=False)
    old = summarize_endpoints(source, tmp_path / "old.csv")
    assert old.rank_floor.iloc[0] == 0
    assert old.mean_final_gap.iloc[0] == old.mean_final_risk.iloc[0]

    # Explicit ranks take precedence over metadata and stay separate.
    full = simulate({**cfg, "teacher_rank": None})
    pd.concat([dense, full]).to_csv(source, index=False)
    curves = summarize_trajectories(source, tmp_path / "summary.csv")
    end = summarize_endpoints(source, tmp_path / "end.csv")
    for table in (curves, end):
        assert table.n.eq(2).all()
        assert table[table.teacher_rank == 2].rank_floor.eq(0.).all()
        assert table[table.teacher_rank == 8].rank_floor.gt(0.).all()
        assert set(table.teacher_rank) == {2, 8}


@pytest.mark.parametrize("rank", [0, -1, 2.5, True, 9])
def test_invalid_teacher_rank_is_not_silently_rounded(rank):
    with pytest.raises(ValueError, match="teacher_rank"):
        rank_risk_floor(8, .35, .35, 2, rank)
