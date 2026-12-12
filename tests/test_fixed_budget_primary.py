import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.fixed_budget_primary import freeze_validation, validate_spec, verify_results
from scripts.fixed_budget_sweep import run_rate, summarize


def specification():
    return json.loads(Path("configs/fixed_budget_primary.json").read_text())


def test_fixed_budget_design_rejects_shared_seeds_and_inexact_budgets():
    spec = specification()
    validate_spec(spec)
    spec["validation"]["init_seed"] = spec["main"]["init_seed"]
    with pytest.raises(ValueError, match="disjoint"):
        validate_spec(spec)
    spec = specification()
    spec["sample_budget"] += 1
    with pytest.raises(ValueError, match="exact multiple"):
        validate_spec(spec)
    spec = specification()
    spec["validation_rates"] = [.003]
    with pytest.raises(ValueError, match="drawn from main_rates"):
        validate_spec(spec)


def test_validation_freeze_extends_focus_to_unexpected_main_winner():
    spec = specification()
    summary = pd.DataFrame({
        "sample_budget": [spec["sample_budget"]] * len(spec["main_rates"]),
        "learning_rate": spec["main_rates"],
        "n": [32] * len(spec["main_rates"]),
        "n_completed": [32] * len(spec["main_rates"]),
        "mean_risk": [0.0 if rate == .002 else 1.0 for rate in spec["main_rates"]],
    })
    frozen = freeze_validation(spec, summary)
    assert frozen["selected_rate"] == .002
    assert frozen["validation_rates"] == sorted(set(spec["validation_rates"] + [.001, .002, .004]))
    assert not frozen["boundary_winner"]
    assert spec["validation_rates"] == [.03, .04, .045, .05, .055, .06, .065, .07]


@pytest.mark.parametrize("damage,reason", [
    ("file", "trajectory files"),
    ("replicate", "replicate"),
    ("step", "saved steps"),
    ("stage", "Stage"),
    ("seed", "data_seed_sequence"),
])
def test_completeness_checks_reject_damaged_trajectories(tmp_path, damage, reason):
    spec = specification()
    spec.update(batch_size=8, sample_budget=40, save_every=2,
                main_rates=[.002], validation_rates=[.002])
    spec["model"].update(d=8, r=4, rs=2)
    records = []
    for stage in ("main", "validation"):
        spec[stage]["replicates"] = 2
        records.extend(run_rate(spec, stage, .002, [40], tmp_path))
    endpoints = pd.DataFrame(records)
    summary = summarize(endpoints)
    frozen = freeze_validation(spec, summary[summary.stage == "main"])
    args = spec, tmp_path, endpoints, summary, frozen
    assert verify_results(*args)["finite_endpoints_matched_to_raw"] == 4

    path = next((tmp_path / "validation").glob("trajectories_*.csv.gz"))
    if damage == "file":
        path.unlink()
    else:
        raw = pd.read_csv(path)
        if damage == "replicate":
            raw = raw[raw.replicate != 0]
        elif damage == "step":
            raw = raw.drop(index=1)
        elif damage == "stage":
            raw.loc[0, "stage"] = "main"
        elif damage == "seed":
            raw.loc[0, "data_seed_sequence"] = "[999]"
        raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match=reason):
        verify_results(*args)
    assert json.loads((tmp_path / "verification.json").read_text())["status"] == "failed"
