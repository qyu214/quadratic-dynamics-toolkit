import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.fixed_budget_sweep import run_rate, select_rates, summarize


def specification():
    return json.loads(Path('configs/fixed_budget_primary.json').read_text())


def test_selection_keeps_finite_excursions_and_does_not_score_survivors_only():
    rows=[]
    for rate, risks, statuses in [(.01,[1.,2.],['stable_observed']*2),
                                   (.02,[.1,np.nan],['stable_observed','nonfinite']),
                                   (.04,[.2,.3],['exploding_finite','stable_observed'])]:
        for risk,status in zip(risks,statuses):
            rows.append(dict(stage='pilot',sample_budget=1024,learning_rate=rate,
                             population_risk=risk,status=status,rank_floor=.05))
    table=summarize(pd.DataFrame(rows))
    assert np.isnan(table.loc[table.learning_rate==.02,'mean_risk'].iloc[0])
    assert select_rates(table)=={1024:.04}
    with pytest.raises(RuntimeError,match='No complete finite cohort'):
        select_rates(table[table.learning_rate==.02])


def test_nested_budget_prefix_equals_separate_run(tmp_path):
    spec=specification()
    spec['model'].update(d=8,r=4,rs=2)
    spec['main']['replicates']=2
    spec['batch_size']=8
    for name in ('nested','short'):
        (tmp_path/name).mkdir()
    nested=pd.DataFrame(run_rate(spec,'main',.002,[64,128],tmp_path/'nested'))
    short=pd.DataFrame(run_rate(spec,'main',.002,[64],tmp_path/'short'))
    first=nested[nested.sample_budget==64].reset_index(drop=True)
    for name in ['population_risk','gap_to_floor','peak_risk','initial_state_sha256','data_seed_sequence']:
        assert first[name].equals(short[name])
    assert first.status.eq('stable_observed').all()


def test_failure_immediately_after_budget_does_not_duplicate_observation(tmp_path, monkeypatch):
    from scripts import fixed_budget_sweep as sweep
    from src.sgd import SGDStabilityError

    def fail_after_first_batch(*args, observer, **kwargs):
        observer(0, 1., 0.)
        observer(1, .8, 0.)
        raise SGDStabilityError(2, "test overflow")

    monkeypatch.setattr(sweep, "solve_minibatch_sgd", fail_after_first_batch)
    spec = specification()
    spec["main"]["replicates"] = 2
    batch = spec["batch_size"]
    runs = run_rate(spec, "main", .002, [batch, 2 * batch], tmp_path)
    assert [r["status"] for r in runs] == ["stable_observed", "nonfinite"] * 2
    raw = pd.read_csv(next((tmp_path / "main").glob("trajectories_*.csv.gz")))
    assert raw.groupby("replicate").step.apply(list).tolist() == [[0, 1], [0, 1]]
