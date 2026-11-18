import json

import numpy as np
import pandas as pd
import pytest

from scripts import _phase1_reference
from src.dgps import make_diagonal_model, initialize_student, initialize_bias
from src.experiment_config import SimulationConfig
from src.experiments import run_experiment, simulate_experiment
from src.methods_optimized import solve_paper_population_gf_optimized as solve


def inputs(r=8):
    rng=np.random.default_rng(123)
    W=initialize_student(rng,16,4); b=initialize_bias(rng)
    lam,B=make_diagonal_model(16,.35,.35,r)
    return W,b,lam,B,np.r_[0,np.geomspace(.001,3,30)]


@pytest.mark.parametrize('r',[4,16])
def test_dense_fallback_exactly_reproduces_archived_phase1(r):
    args=inputs(r)
    old=_phase1_reference.solve_paper_population_gf_optimized(*args,rtol=1e-8,atol=1e-10)
    new=solve(*args,rtol=1e-8,atol=1e-10,risk_evaluator='dense')
    for actual,expected in zip(new,old):
        np.testing.assert_array_equal(actual,expected)
    efficient=solve(*args,rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose(efficient[1:],old[1:],rtol=1e-12,atol=2e-14)


@pytest.mark.parametrize('method',['RK45','DOP853','LSODA'])
def test_methods_against_high_accuracy_reference(method):
    args=inputs()
    reference=solve(*args,method='DOP853',rtol=1e-12,atol=1e-14,risk_evaluator='dense')
    _,risk,e,diag=solve(*args,method=method,rtol=1e-10,atol=1e-12,return_diagnostics=True)
    np.testing.assert_allclose(risk,reference[1],rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose(e,reference[2],rtol=1e-7,atol=1e-9)
    assert diag['nfev'] > diag['accepted_steps'] > 0
    assert diag['saved_points']==len(args[-1])
    json.dumps(diag,allow_nan=False)
    assert diag['retained_state_bytes']==(16*4+1)*8*len(args[-1])


def test_output_grid_does_not_control_accepted_steps():
    args=inputs()
    for method in ('RK45','DOP853'):
        small=solve(*args[:-1],[0,3],method=method,return_diagnostics=True)[-1]
        large=solve(*args[:-1],np.linspace(0,3,501),method=method,return_diagnostics=True)[-1]
        assert small['accepted_steps']==large['accepted_steps']
        if method=='RK45':
            assert small['nfev']==large['nfev']
        else:  # DOP853 evaluates extra stages to form its dense interpolant.
            assert large['nfev']>=small['nfev']


@pytest.mark.parametrize('settings',[{'method':'BDF'}, {'method':[]},
    {'method':'LSODA','d':256,'rs':32}, {'risk_evaluator':'unsafe_trace'}])
def test_invalid_numerical_options(settings):
    with pytest.raises(ValueError):
        SimulationConfig(**settings)


def test_method_conditions_diagnostics_and_replay(tmp_path):
    spec={'study_id':'methods','base':{'d':8,'rs':2,'time_max':.5,
          'n_time_points':5,'replicates':1},
          'sweep':{'parameter':'method','values':['RK45','DOP853','LSODA']}}
    output=run_experiment(spec,tmp_path/'run')
    saved=pd.read_csv(output/'solver_diagnostics.csv')
    assert set(saved.method)=={'RK45','DOP853','LSODA'}
    assert saved.condition_id.nunique()==3
    assert saved.nfev.gt(0).all() and saved.nlu.ge(0).all()
    resolved=json.loads((output/'resolved_config.json').read_text())
    first=simulate_experiment(spec)
    pd.testing.assert_frame_equal(first,simulate_experiment(resolved),check_exact=True)
    pd.testing.assert_frame_equal(first,simulate_experiment(spec,workers=2),check_exact=True)
