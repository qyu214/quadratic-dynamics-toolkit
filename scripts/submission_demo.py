"""Run, validate and replay the final-project example without Streamlit.

The default example contains three spectral conditions, three paired random
initializations per condition, and 161 saved times per trajectory. All output
goes to a new directory; no existing run is overwritten. Runtime is recorded,
not used as a machine-dependent pass/fail threshold.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "final_project_validation.json"


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_rank_floors(experiment):
    """Compare normalized spectral tails with an attainable dense-risk oracle."""
    import numpy as np
    import pandas as pd
    from src.dgps import make_diagonal_spectrum
    from src.methods import population_risk_and_gradients
    from src.metrics import rank_risk_floor

    rows = []
    for condition in experiment.conditions:
        cfg = condition.config
        # Independent analytic expression: this uses neither the model
        # constructor's normalization nor rank_risk_floor's implementation.
        weights = np.arange(1.0, cfg.r + 1) ** (-2 * (cfg.alpha + cfg.beta))
        theory = float(weights[cfg.rs:].sum() / weights.sum())
        lam, diagonal = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
        spectrum = lam * diagonal
        spectral = float(np.sum(spectrum[cfg.rs:]**2))
        backend = rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r)
        W = np.zeros((cfg.d, cfg.rs))
        k = min(cfg.r, cfg.rs)
        W[np.arange(k), np.arange(k)] = np.sqrt(cfg.rs * diagonal[:k])
        b = float(np.dot(lam, np.sum(W * W, axis=1) / cfg.rs))
        attained = population_risk_and_gradients(W, b, lam, np.diag(diagonal))[0]
        np.testing.assert_allclose([spectral, backend, attained], theory, rtol=1e-13, atol=2e-15)
        np.testing.assert_allclose(np.linalg.norm(spectrum), 1.0, rtol=1e-14)
        rows.append({"condition_id": cfg.condition_id, "label": condition.label,
                     "analytic_floor": theory, "spectral_floor": spectral,
                     "backend_floor": backend, "attainable_dense_risk": attained})
    return pd.DataFrame(rows)


def verify_bundle(path, experiment, *, floor_tolerance=1e-10):
    """Check the saved bundle rather than relying on a successful process exit."""
    import numpy as np
    from src.experiment_config import ExperimentConfig
    from src.metrics import rank_risk_floor
    from src.ui_support import read_result_csv  # This adapter has no Streamlit dependency.

    names = ["config.json", "resolved_config.json", "conditions.json", "metadata.json",
             "trajectories.csv", "summary.csv", "endpoints.csv", "solver_diagnostics.csv"]
    names += [f"figures/learning_curves_{scale}.{extension}"
              for scale in experiment.plot_scales for extension in ("png", "pdf")]
    _require(all((path / name).is_file() and (path / name).stat().st_size > 0 for name in names),
             f"Missing or empty artifact in {path}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    _require(metadata.get("status") == "complete", f"Incomplete run: {path}")
    for name in ("config.json", "resolved_config.json"):
        saved = json.loads((path / name).read_text(encoding="utf-8"))
        _require(ExperimentConfig.from_dict(saved).to_dict() == experiment.to_dict(),
                 f"Configuration replay mismatch in {name}")
    conditions = json.loads((path / "conditions.json").read_text(encoding="utf-8"))
    _require([row["condition_id"] for row in conditions] ==
             [condition.config.condition_id for condition in experiment.conditions],
             "Resolved condition identities do not match the configuration")
    frames = {name: read_result_csv((path / f"{name}.csv").read_bytes())
              for name in ("trajectories", "summary", "endpoints", "solver_diagnostics")}
    raw, diagnostics = frames["trajectories"], frames["solver_diagnostics"]
    expected_trajectories = sum(c.config.replicates for c in experiment.conditions)
    expected_rows = sum(c.config.replicates * len(c.config.build_times()) for c in experiment.conditions)
    expected_summary = sum(len(c.config.build_times()) for c in experiment.conditions)
    _require(len(raw) == expected_rows, "Unexpected raw timepoint count")
    _require(len(diagnostics) == expected_trajectories, "Unexpected solver-diagnostics count")
    _require(len(frames["summary"]) == expected_summary, "Unexpected summary count")
    _require(len(frames["endpoints"]) == len(experiment.conditions), "Unexpected endpoint count")
    _require(not raw.duplicated(["condition_id", "replicate", "time"]).any(),
             "Duplicate trajectory observations")
    _require(metadata.get("trajectory_count") == expected_trajectories and
             metadata.get("timepoint_rows") == expected_rows, "Metadata counts do not match the outputs")
    columns = ["time", "population_risk", "bias_mismatch", "rank_floor", "gap_to_floor"]
    _require(np.isfinite(raw[columns].to_numpy()).all(), "Nonfinite trajectory output")
    _require(np.isfinite(diagnostics.select_dtypes(include="number").to_numpy()).all(),
             "Nonfinite solver diagnostics")
    _require((raw.population_risk >= raw.rank_floor - floor_tolerance).all(),
             "Risk lies below its rank floor beyond the stated roundoff allowance")
    np.testing.assert_allclose(raw.gap_to_floor, raw.population_risk - raw.rank_floor,
                               rtol=1e-13, atol=1e-15)
    for condition in experiment.conditions:
        cfg = condition.config
        group = raw[raw.condition_id == cfg.condition_id]
        floor = rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r)
        np.testing.assert_allclose(group.rank_floor, floor, rtol=1e-13, atol=2e-15)
        _require(set(group.replicate) == set(range(cfg.replicates)), "Missing or extra replicate")
        for _, trajectory in group.groupby("replicate", sort=False):
            np.testing.assert_array_equal(trajectory.time, cfg.build_times())
        diag = diagnostics[diagnostics.condition_id == cfg.condition_id]
        _require(len(diag) == cfg.replicates and set(diag.replicate) == set(range(cfg.replicates)) and
                 diag.saved_points.eq(len(cfg.build_times())).all(),
                 "Solver saved-point counts differ from the requested grid")
    counts = {"conditions": len(experiment.conditions), "trajectories": expected_trajectories,
              "raw_rows": len(raw), "summary_rows": len(frames["summary"]),
              "endpoint_rows": len(frames["endpoints"]), "diagnostic_rows": len(diagnostics)}
    checks = {"all_artifacts_present": True, "metadata_complete": True,
              "saved_configs_parse_and_match": True, "counts_and_time_grids_match": True,
              "finite_trajectories_and_diagnostics": True, "risk_above_rank_floor": True,
              "saved_floors_match_model": True, "saved_gap_matches_risk_minus_floor": True}
    return frames, metadata, counts, checks


def run_demo(output=None, *, config_path=DEFAULT_CONFIG):
    """Create a checked original run and a run from its saved resolved config."""
    import numpy as np
    import pandas as pd
    from src.experiment_config import ExperimentConfig
    from src.experiments import run_experiment

    start = perf_counter()
    config_path = Path(config_path)
    spec = json.loads(config_path.read_text(encoding="utf-8"))
    experiment = ExperimentConfig.from_dict(spec)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(output) if output is not None else ROOT / "results" / "experiments" / f"submission_demo-{stamp}"
    # Parse the inputs before creating anything, and refuse to reuse a directory.
    output.mkdir(parents=True, exist_ok=False)
    acceptance = {"status": "running", "created_utc": stamp, "config_path": str(config_path.resolve()),
                  "checks": {}, "floor_absolute_tolerance": 1e-10}
    _write_json(output / "acceptance.json", acceptance)
    try:
        first_path = run_experiment(spec, output / "run")
        first, first_metadata, counts, first_checks = verify_bundle(first_path, experiment)
        acceptance.update(code=first_metadata["code"], environment=first_metadata["environment"],
                          thread_environment=first_metadata["thread_environment"], counts=counts)
        acceptance["checks"]["run"] = first_checks
        floors = verify_rank_floors(experiment)
        floors.to_csv(output / "rank_floors.csv", index=False)
        acceptance["checks"]["independent_analytic_spectral_and_dense_floor_agreement"] = True
        replay_spec = json.loads((first_path / "resolved_config.json").read_text(encoding="utf-8"))
        replay_path = run_experiment(replay_spec, output / "replay")
        replay, replay_metadata, replay_counts, replay_checks = verify_bundle(replay_path, experiment)
        _require(replay_counts == counts, "Replayed output counts changed")
        acceptance["checks"]["replay"] = replay_checks
        for name in ("trajectories", "summary", "endpoints"):
            pd.testing.assert_frame_equal(first[name], replay[name], check_exact=True)
        # Performance measurements are allowed to vary. Solver work, sampled
        # values and all other deterministic diagnostic fields must agree.
        timing_columns = [name for name in first["solver_diagnostics"] if name.endswith("_seconds")]
        pd.testing.assert_frame_equal(first["solver_diagnostics"].drop(columns=timing_columns),
                                      replay["solver_diagnostics"].drop(columns=timing_columns), check_exact=True)
        acceptance["checks"]["saved_config_replay_identical"] = True
        acceptance["checks"]["solver_diagnostics_identical_except_timings"] = True
        acceptance["replay_max_absolute_differences"] = {
            name: float(np.max(np.abs(first["trajectories"][name] - replay["trajectories"][name])))
            for name in ("time", "population_risk", "bias_mismatch", "rank_floor", "gap_to_floor")}
        acceptance.update(status="passed", elapsed_seconds=perf_counter() - start,
                          simulation_seconds={"run": first_metadata["simulation_seconds"],
                                              "replay": replay_metadata["simulation_seconds"]},
                          notes=["Exact replay is checked within this environment; no cross-platform bitwise claim.",
                                 "Floor checks do not certify ODE error or prove convergence to the floor.",
                                 "Runtime is recorded without a hardware-dependent pass/fail threshold."])
    except Exception as exc:
        acceptance.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                          elapsed_seconds=perf_counter() - start)
        _write_json(output / "acceptance.json", acceptance)
        raise
    _write_json(output / "acceptance.json", acceptance)
    return output, acceptance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="Experiment JSON; defaults to the complete final-project example")
    parser.add_argument("--output", type=Path, help="New output directory; defaults to a timestamped directory")
    args = parser.parse_args()
    try:
        output, acceptance = run_demo(args.output, config_path=args.config)
    except (ValueError, OSError, AssertionError) as exc:
        parser.error(str(exc))
    counts = acceptance["counts"]
    print(f"Submission demo PASSED: {counts['conditions']} conditions, {counts['trajectories']} trajectories, "
          f"{counts['raw_rows']} saved timepoint rows per run.")
    print("Saved-config replay matches exactly; independent rank-floor checks passed.")
    print(f"Completed in {acceptance['elapsed_seconds']:.2f} seconds. Evidence: {output / 'acceptance.json'}")


if __name__ == "__main__":
    main()
