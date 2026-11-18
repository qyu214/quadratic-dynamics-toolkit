"""Replay the recorded SGD paths through the Explorer and check dense reference diagnostics."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.lr_pilot import explorer_spec
from scripts.reliable_rate_pilot import trajectory_runner
from src import optimizer_experiments
from src.methods import population_risk_and_gradients
from src.risk import population_risk
from src.sgd_reliability import classify_path


def verify(folder):
    plan = json.loads((folder/"plan.json").read_text())
    metrics = ("feature_risk", "bias_risk", "trace_M", "weight_gradient_energy",
               "bias_gradient_energy", "gradient_energy")
    numeric = ["lr", "delta", "population_risk", "bias_mismatch", *metrics]
    conv = {key: lambda x: float(x) if x else np.nan for key in numeric}
    states = pd.read_csv(folder/"trajectories.csv.gz", converters=conv)
    runs = pd.read_csv(folder/"runs.csv", converters={"lr": float, "delta": float})
    max_error = {k: 0. for k in metrics}
    max_scaled = max_error.copy()
    checked = 0
    for (rate, delta), group in states.groupby(["lr", "delta"]):
        spec = explorer_spec(plan["model"], plan["horizon"], 1, {"replay": rate},
                             (plan["init_seed"], plan["data_seed"]), plan["replicates"])
        spec["save_every"] = 1
        spec["optimizers"][0]["bias_lr"] = rate*(1/delta)
        cfg = optimizer_experiments.validate(spec)
        simulate = trajectory_runner(cfg)
        for rep, path in group.groupby("replicate"):
            dense_rows = []

            def inspect_state(W, b, lam, teacher, **kwargs):
                result = population_risk(W, b, lam, teacher, **kwargs)
                _, grad, _, e = population_risk_and_gradients(W, b, lam, np.diag(teacher))
                unweighted = W @ W.T / W.shape[1]
                A = np.sqrt(lam)[:, None] * (unweighted-np.diag(teacher)) * np.sqrt(lam)
                squared_grad = np.linalg.norm(grad.reshape(-1))**2
                dense_rows.append((np.linalg.norm(A)**2, .5*e**2, np.dot(np.diag(unweighted), lam),
                                   squared_grad, e**2/delta, squared_grad+e**2/delta))
                return result

            # Observe scratch states only during the reference run. Return the original risk.
            with patch.object(optimizer_experiments, "population_risk", inspect_state):
                points, summary = simulate(cfg["optimizers"][0], rep)
            reference = pd.DataFrame(points)
            for name in ("population_risk", "bias_mismatch", "step"):
                np.testing.assert_array_equal(path[name].to_numpy(), reference[name].to_numpy())
            saved, = runs[(runs.lr == rate) & (runs.delta == delta) & (runs.replicate == rep)].to_dict("records")
            for key in ("status", "initial_state_sha256", "initial_seed_sequence", "data_seed_sequence",
                        "noise_seed_sequence", "last_finite_step"):
                assert summary[key] == saved[key], key
            cls = classify_path(reference.step, reference.population_risk, summary["status"], plan["horizon"])
            for key in ("complete", "success", "finite_excursion", "trend", "down_steps", "up_steps"):
                assert cls[key] == saved[key], key
            for i, key in enumerate(metrics):
                truth = np.asarray(dense_rows)[:, i]
                values = path[key].to_numpy()
                np.testing.assert_allclose(values, truth, rtol=3e-12, atol=3e-14)
                absolute = np.abs(values-truth)
                max_error[key] = max(max_error[key], float(np.max(absolute)))
                max_scaled[key] = max(max_scaled[key], float(np.max(absolute/np.maximum(1., np.abs(truth)))))
            checked += 1
    n = len(plan["matrix_rates"])*len(plan["deltas"])*plan["replicates"]
    if checked != n or len(runs) != n:
        raise ValueError("Missing or duplicated planned paths")
    return dict(paths=checked, finite_states=len(states), population_risk_and_mismatch="identical to Explorer",
                maximum_absolute_discrepancies=max_error, maximum_scaled_discrepancies=max_scaled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), indent=2))
