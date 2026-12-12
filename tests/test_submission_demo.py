"""Exercise the reviewer-facing run/replay contract on a small real experiment."""
import json

import pytest

from scripts.submission_demo import run_demo


def test_submission_demo_checks_real_outputs_and_never_overwrites(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"study_id": "001", "base": {
        "d": 8, "r": 4, "rs": 2, "replicates": 2, "time_max": .1,
        "n_time_points": 3, "time_grid": "linear"},
        "conditions": [{"label": "NA", "beta": .1}, {"label": "null", "beta": .6}],
        "plot_scales": ["linear"]}))
    path, acceptance = run_demo(tmp_path / "demo", config_path=config)
    assert acceptance["status"] == "passed"
    assert acceptance["counts"]["raw_rows"] == 12
    assert acceptance["counts"]["trajectories"] == 4
    assert acceptance["checks"]["saved_config_replay_identical"]
    assert not any(acceptance["replay_max_absolute_differences"].values())
    original = (path / "acceptance.json").read_bytes()
    with pytest.raises(FileExistsError):
        run_demo(path, config_path=config)
    assert (path / "acceptance.json").read_bytes() == original
