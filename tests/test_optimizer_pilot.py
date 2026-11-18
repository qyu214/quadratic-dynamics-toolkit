"""Protect paired tuning/held-out design and failed-candidate selection."""
import pandas as pd
import pytest

from scripts.optimizer_pilot import METHODS, RATES, SEEDS, select_rates, interval


def test_pilot_equal_trials_separate_streams_and_failure_exclusion():
    assert len({seed for pair in SEEDS.values() for seed in pair}) == 6
    assert all(len(RATES[m]) == 3 for m in METHODS)
    rows = [dict(label=f"{method}-{lr:g}", replicate=rep, gap_to_floor=i,
                 status="nonfinite" if i == 0 and rep == 1 else "bounded_finite")
            for method in METHODS for i,lr in enumerate(RATES[method]) for rep in range(4)]
    stats, selected = select_rates(pd.DataFrame(rows))
    assert stats.planned.eq(4).all()
    assert selected == {method: RATES[method][1] for method in METHODS}
    for row in rows:
        row["status"] = "exploding_finite"
    with pytest.raises(ValueError, match="No eligible"):
        select_rates(pd.DataFrame(rows))


def test_paired_interval_preserves_difference_and_suppresses_incomplete_endpoint():
    import numpy as np
    assert interval([2.,2.,2.]) == (2.,2.,2.)
    assert np.isnan(interval([2.,np.nan,2.])).all()
