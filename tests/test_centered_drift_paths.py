import numpy as np
import pandas as pd

from scripts.centered_drift_paths import coupled_inputs, run_study, study_design
from src.centered_padding import controlled_model


def test_paired_gaussian_streams_and_separate_initializations():
    fixed, s, h = controlled_model("head")
    padded, t, j = controlled_model("spike")
    h0, x, y = coupled_inputs(fixed, s, h, "head_supported", 910, 3, 10)
    p0, xx, yy = coupled_inputs(padded, t, j, "head_supported", 910, 3, 10)
    np.testing.assert_array_equal(x, xx[:, :2])
    np.testing.assert_array_equal(y, yy)
    np.testing.assert_array_equal(h0, p0[:2])
    np.testing.assert_array_equal(p0[2:], 0.)
    a, _, _ = coupled_inputs(fixed, s, h, "standard_gaussian", 910, 3, 10)
    b, _, _ = coupled_inputs(padded, t, j, "standard_gaussian", 910, 3, 10)
    np.testing.assert_allclose(a*np.sqrt(2), b[:2]*np.sqrt(5), rtol=4e-16)
    assert np.linalg.norm(b[2:]) > 0


def test_replay_protocols_padding_and_drift(tmp_path):
    design = study_design("smoke")
    a = run_study(design, tmp_path/"a")
    b = run_study(design, tmp_path/"b")
    for key in a:
        pd.testing.assert_frame_equal(a[key], b[key], check_exact=True)
    ep = a["endpoints"]
    assert all(ep.query("protocol == 'fixed_samples'").horizon == 8)
    np.testing.assert_array_equal(ep.query("protocol == 'fixed_gf_time'").gf_time, .08)
    assert set(ep.query("protocol == 'fixed_gf_time'").horizon) == {4, 16}
    pairs = a["padding_pairs"].query("initialization == 'head_supported'")
    np.testing.assert_allclose(pairs.padded_minus_head, pairs.head_block_difference + pairs.tail_risk, atol=1e-14)
    first = pairs.query("step == 1")
    assert first.tail_risk.gt(0).all()
    np.testing.assert_allclose(first.padded_minus_head, first.tail_risk, atol=1e-14)
    d = a["checkpoints"]
    expected = d.eta * (-d.gradient_energy + d.eta*(d.C2 + d.eta*(d.C3 + d.eta*d.C4)))
    np.testing.assert_allclose(d.expected_change, expected)
    controlled = a["paths"].query("initialization == 'head_supported'")
    differences = controlled.pivot(index=["replicate","eta","step"], columns="spectrum", values="gf_risk")
    np.testing.assert_allclose(differences["head"], differences["spread"], atol=1e-10, rtol=0)
