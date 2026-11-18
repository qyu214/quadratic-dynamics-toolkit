"""Protect the numerical study's calibration, model controls and scalar rate."""
import numpy as np

from scripts.lr_pilot import CASES, DELTA, explorer_spec, model, scale_rates, tuner_spec


def test_candidate_scales_coincide_at_anchor_and_respond_to_batch():
    rates = scale_rates(.32,32,0.,1)
    np.testing.assert_allclose(list(rates.values()),.01,rtol=2e-15)
    online=scale_rates(.32,32,.6,1)
    batched=scale_rates(.32,32,.6,8)
    assert batched["linear_batch_trace"] == 8*online["linear_batch_trace"]
    assert online["inverse_trace"] > online["inverse_d"]
    assert batched["saturated"] < batched["linear_batch_trace"]


def test_matched_models_initial_scale_budget_and_manuscript_bias():
    assert CASES[0][1:] == (32,0.,1,256,"standard")
    for _,d,beta,batch,budget,init in CASES:
        settings=model(d,beta,init)
        assert settings["bias_initialization"]=="normal" and np.isclose(settings["alpha"]+beta,.7)
        assert budget % batch==0
        if init=="rescaled":
            trace=sum(np.arange(1.,d+1)**(-beta))
            assert np.isclose(settings["initialization_std"]**2*trace,1)
        ts=tuner_spec(settings,budget,batch)
        exp=explorer_spec(settings,budget,batch,{"eta":.01},(1,2),4)
        assert ts["bias_lr_ratio"]==1/DELTA
        assert exp["optimizers"][0]["bias_lr"]==.01*ts["bias_lr_ratio"]
