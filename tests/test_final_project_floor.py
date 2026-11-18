import json
from pathlib import Path

from scripts.validate_final_project import verify_floors
from src.experiment_config import ExperimentConfig


def test_requested_final_project_floors_agree_and_are_attainable():
    config = Path(__file__).resolve().parents[1] / "configs/final_project_validation.json"
    experiment = ExperimentConfig.from_dict(json.loads(config.read_text()))
    assert [c.config.beta for c in experiment.conditions] == [.1, .35, .6]
    floors = verify_floors(experiment)
    assert len(floors) == 3
    assert floors.theoretical_floor.nunique() == 1
