import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.fixed_budget_primary import freeze_validation, validate_spec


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
