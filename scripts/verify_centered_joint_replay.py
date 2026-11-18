"""Replay the original joint portion of a saved centered-SGD pilot through Optimizer Explorer."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.reliable_rate_pilot import trajectory_runner
from src.optimizer_experiments import MODEL_DEFAULTS, validate


def verify(folder):
    plan = json.loads((folder/"plan.json").read_text())
    key = ["d", "beta", "lr", "replicate"]
    raw = pd.read_csv(folder/"trajectories.csv.gz",
                      converters={"population_risk": float, "bias_mismatch": float, "lr": float})
    paths = raw.loc[raw.method == "joint"].groupby(key)
    runs = pd.read_csv(folder/"runs.csv", converters={"lr": float})
    summaries = runs.loc[runs.method == "joint"].set_index(key)
    if not summaries.index.is_unique:
        raise ValueError("Duplicate saved joint paths")
    errors = {"population_risk": 0., "bias_mismatch": 0.}
    statuses = Counter()
    n_states = n_paths = 0
    for model in plan["models"]:
        for rate in plan["matrix_rates"]:
            config = validate(dict(model={k: model[k] for k in MODEL_DEFAULTS},
                                   protocol="steps", budget=plan["horizon"], save_every=plan["save_every"],
                                   data_seed=plan["data_seed"], noise_std=plan["noise_std"],
                                   optimizers=[dict(algorithm="sgd", batch_size=plan["batch_size"],
                                                    lr=rate, bias_lr=rate*(1/model["delta"]))]))
            replay = trajectory_runner(config)
            for rep in range(plan["replicates"]):
                identity = (model["d"], model["beta"], rate, rep)
                points, reference = replay(config["optimizers"][0], rep)
                info = summaries.loc[identity]
                if points:
                    saved = paths.get_group(identity)
                    for field in ("step", *errors):
                        expected = np.asarray([p[field] for p in points])
                        actual = saved[field].to_numpy()
                        np.testing.assert_array_equal(actual, expected, err_msg=f"{identity}: {field}")
                        if field in errors:
                            errors[field] = max(errors[field], float(np.max(np.abs(actual - expected))))
                for field in ("status", "last_finite_step", "initial_seed_sequence",
                              "data_seed_sequence", "noise_seed_sequence"):
                    if info[field] != reference[field]:
                        raise ValueError(f"{identity}: mismatched {field}")
                saved_failure = None if pd.isna(info.failure_step) else int(info.failure_step)
                if saved_failure != reference["failure_step"]:
                    raise ValueError(f"{identity}: mismatched failure step")
                n_states += len(points)
                n_paths += 1
                statuses[reference["status"]] += 1
    if n_paths != len(summaries) or n_states != int(paths.size().sum()):
        raise ValueError("Saved joint cohort does not match replayed cohort")
    return dict(reference="src.optimizer_experiments._trajectory", joint_paths=n_paths,
                finite_states=n_states, maximum_absolute_errors=errors, matched_status_counts=dict(statuses),
                matched_last_finite_steps=n_paths, matched_failure_steps_including_missing=n_paths,
                exact_observations=["step", "population_risk", "bias_mismatch"],
                seed_sequences_matched=["initial", "data", "noise"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder), indent=2))
