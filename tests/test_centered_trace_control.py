import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.centered_sgd_pilot import run_path, scaled_spectrum
from src.experiment_config import SimulationConfig
from src.metrics import rank_risk_floor
from src.sgd import sample_batch


PILOT = Path(__file__).resolve().parents[1] / "results" / "centered_sgd_pilot"


def source_model(beta):
    plan = json.loads((PILOT/"plan.json").read_text())
    config, = [SimulationConfig(**m) for m in plan["models"] if (m["d"], m["beta"]) == (32, beta)]
    return config, plan


def test_matched_trace_and_labels_hold_for_same_underlying_gaussian_samples():
    iso, _ = source_model(0.)
    color, _ = source_model(.6)
    l_color, h_color = scaled_spectrum(color, 1.)
    scale = float(l_color.mean())
    l_iso, h_iso = scaled_spectrum(iso, 1.)
    l, h = scaled_spectrum(iso, scale)
    assert np.all(l == scale)
    assert l.sum() == pytest.approx(l_color.sum(), rel=4e-16)
    for spectrum, teacher in ((l_color, h_color), (l_iso, h_iso)):
        np.testing.assert_allclose(l*h, spectrum*teacher, rtol=4e-16)
        xa, ya = sample_batch(np.random.default_rng(2310), np.random.default_rng(2412), 20, l, h, 0.)
        xb, yb = sample_batch(np.random.default_rng(2310), np.random.default_rng(2412), 20, spectrum, teacher, 0.)
        np.testing.assert_allclose(xa/np.sqrt(l), xb/np.sqrt(spectrum), atol=3e-16)
        np.testing.assert_allclose(ya, yb, atol=3e-15)
    floor = rank_risk_floor(iso.d, iso.beta, iso.alpha, iso.rs, iso.r)
    np.testing.assert_allclose(np.sort((l*h)**2)[::-1][iso.rs:].sum(), floor, rtol=4e-16)


@pytest.mark.parametrize("lr", [.016, .032])
def test_default_scale_reproduces_archived_bounded_and_nonfinite_paths(lr):
    iso, plan = source_model(0.)
    rows, actual = run_path(iso, plan["data_seed"], "centered", lr, 0, plan["horizon"])
    with gzip.open(PILOT/"trajectories.csv.gz", "rt") as data:
        saved = [row for row in csv.DictReader(data) if
                 (row["method"], int(row["d"]), float(row["beta"]), float(row["lr"]), int(row["replicate"]))
                 == ("centered", 32, 0., lr, 0)]
    np.testing.assert_array_equal([r["feature_risk"] for r in rows], [float(r["feature_risk"]) for r in saved])
    assert actual["last_finite_step"] == int(saved[-1]["step"])
    assert actual["complete"] == (lr == .016)
