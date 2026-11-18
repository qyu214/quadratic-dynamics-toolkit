import numpy as np
import pandas as pd
import pytest

from scripts.report_sgd_mechanism import drift_budgets, future_windows
from src.sgd_component_drift import frozen_window_weights


def test_residual_accounting_and_missing_increments():
    n = 256
    steps = pd.DataFrame(dict(step=range(n), replicate=0, lr=.016, delta=.05))
    for mode, increments in (("conditional", (2., -1.)), ("realized", (1., 3.))):
        for name, val in zip(("feature", "bias", "total"), (*increments, sum(increments))):
            steps[mode+"_"+name+"_drift"] = val
    steps.loc[129,"realized_bias_drift"] = np.nan
    out = drift_budgets(steps)
    feature = out[out.quantity=="feature"].set_index("step")
    bias = out[out.quantity=="bias"].set_index("step")
    assert feature.loc[0,"innovation"] == 0.
    assert feature.loc[256,"innovation"] == -256.
    assert np.isfinite(bias.loc[129,"innovation"]) and np.isnan(bias.loc[256,"innovation"])
    assert np.isfinite(bias.loc[256,"predicted"])
    wf, wb, _ = frozen_window_weights(.016,.05)
    potential = out[out.quantity=="potential"].set_index("step")
    assert potential.loc[1,"innovation"] == pytest.approx(-wf+4*wb)


def test_future_windows_use_only_future_updates_and_retain_missingness():
    p=pd.DataFrame(dict(lr=.016, delta=.05, replicate=0, step=range(131),
                        feature_risk=1., bias_risk=.5, population_risk=np.arange(131.)))
    out=future_windows(p)
    assert list(out.step)==[0,64,128,192]
    np.testing.assert_allclose(out.realized_window_risk[:2],[32.5,96.5])
    assert pd.isna(out.realized_window_risk[2:]).all()
    assert np.isfinite(out.frozen_weight_forecast[2]) and np.isnan(out.frozen_weight_forecast[3])
