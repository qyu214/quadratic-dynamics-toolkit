"""Validate the final-project scenario through the CLI backend and Streamlit.

Uses the existing runner and output format. Timing repeats are independent
fresh processes; model replicates are paired across modes by the original seed
convention. Peak RSS includes imports and is sampled before and after plotting.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from scripts.benchmark_numerics import THREADS, peak_mib


CONFIG = Path(__file__).resolve().parents[1] / "configs/final_project_validation.json"


def read_frame(path):
    import pandas as pd
    # Explicit conversion preserves tiny floating differences on CSV replay.
    sample = pd.read_csv(path, nrows=1)
    converters = {name: float for name in sample.select_dtypes("float").columns}
    return pd.read_csv(path, converters=converters)


def worker(spec, output):
    from src import experiments
    original = experiments.simulate_experiment
    measurements = {"before_simulation_peak_mib": peak_mib()}

    def measured(*args, **kwargs):
        result = original(*args, **kwargs)
        measurements["simulation_peak_mib"] = peak_mib()
        return result

    experiments.simulate_experiment = measured
    start = perf_counter()
    path = experiments.run_experiment(spec, output)
    measurements.update(total_seconds=perf_counter() - start, complete_peak_mib=peak_mib())
    metadata = json.loads((path / "metadata.json").read_text())
    diagnostics = read_frame(path / "solver_diagnostics.csv")
    measurements.update(simulation_seconds=metadata["simulation_seconds"],
                        sum_solver_seconds=float(diagnostics.runtime_seconds.sum()),
                        sum_risk_seconds=float(diagnostics.risk_seconds.sum()),
                        nfev=int(diagnostics.nfev.sum()), accepted_steps=int(diagnostics.accepted_steps.sum()),
                        largest_retained_state_mib=float(diagnostics.retained_state_bytes.max() / 1024**2))
    (path / "resource_measurements.json").write_text(json.dumps(measurements, indent=2) + "\n")
    return measurements


def run_child(spec, output):
    command = [sys.executable, "-m", "scripts.validate_final_project", "--worker", json.dumps(spec), "--output", str(output)]
    proc = subprocess.run(command, env={**os.environ, **THREADS}, text=True, capture_output=True, timeout=300)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)


def verify_floors(experiment):
    import numpy as np
    import pandas as pd
    from src.dgps import make_diagonal_spectrum
    from src.methods import population_risk_and_gradients
    from src.metrics import rank_risk_floor

    # Independent analytic tail sum with the requested fixed exponent and rank.
    weights = np.arange(1., 129.) ** -1.4
    theory = float(weights[32:].sum() / weights.sum())
    records, spectra = [], []
    for condition in experiment.conditions:
        cfg = condition.config
        assert (cfg.d, cfg.r, cfg.rs, cfg.time_max) == (256, 128, 32, 80.)
        lam, diagonal = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
        spectrum = lam * diagonal
        spectra.append(spectrum)
        spectral_floor = float(np.sum(spectrum[cfg.rs:]**2))
        backend_floor = rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r)
        W = np.zeros((cfg.d, cfg.rs))
        W[np.arange(cfg.rs), np.arange(cfg.rs)] = np.sqrt(cfg.rs * diagonal[:cfg.rs])
        b = float(np.dot(lam, np.sum(W * W, axis=1) / cfg.rs))
        attained = population_risk_and_gradients(W, b, lam, np.diag(diagonal))[0]
        np.testing.assert_allclose([spectral_floor, backend_floor, attained], theory, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(np.linalg.norm(spectrum), 1., rtol=1e-15)
        assert np.count_nonzero(diagonal) == 128
        records.append(dict(alpha=cfg.alpha, beta=cfg.beta, theoretical_floor=theory,
                            spectral_floor=spectral_floor, backend_floor=backend_floor,
                            attainable_dense_risk=attained))
    for spectrum in spectra[1:]:
        np.testing.assert_allclose(spectrum, spectra[0], rtol=1e-14, atol=1e-15)
    return pd.DataFrame(records)


def compare_runs(first, second, *, strict=True):
    import numpy as np
    left, right = [read_frame(Path(p) / "trajectories.csv") for p in (first, second)]
    keys = ["beta", "replicate", "time"]
    paired = left.merge(right, on=keys, suffixes=("_retained", "_other"), validate="one_to_one")
    assert len(paired) == len(left) == len(right)
    assert paired.seed_sequence_retained.equals(paired.seed_sequence_other)
    for field in ("population_risk", "bias_mismatch"):
        paired[field + "_difference"] = paired[field + "_other"] - paired[field + "_retained"]
        if strict:
            np.testing.assert_allclose(paired[field + "_other"], paired[field + "_retained"], rtol=1e-12, atol=2e-14)
    if strict:
        a, b = [read_frame(Path(p) / "solver_diagnostics.csv").sort_values(["beta", "replicate"])
                for p in (first, second)]
        for field in ("nfev", "accepted_steps", "saved_points"):
            np.testing.assert_array_equal(a[field], b[field])
    return paired


def verify_ui(spec, output, retained, stream):
    from unittest.mock import Mock, patch
    from streamlit.testing.v1 import AppTest
    from src import ui_support as ui
    from src.experiment_config import ExperimentConfig

    execute = Mock(wraps=ui.execute_experiment)
    with patch.object(ui, "RESULTS_DIR", output), patch.object(ui, "execute_experiment", execute):
        app = AppTest.from_file(str(CONFIG.parents[1] / "streamlit_app.py"), default_timeout=60).run()
        app.radio(key="experiment_mode").set_value("Constrained sweep").run()
        app.text_input(key="study_id").set_value(spec["study_id"])
        app.text_input(key="constraint_betas").set_value("0.1, 0.35, 0.6")
        app.number_input(key="constraint_c").set_value(.7)
        for key in ("d", "r", "rs", "time_max", "replicates", "seed", "n_time_points"):
            app.number_input(key=key).set_value(spec["base"][key])
        app.run()
        assert not app.exception and not app.error and execute.call_count == 0
        paths = []
        for storage, reference in (("retained", retained), ("stream", stream)):
            app.selectbox(key="state_storage").set_value(storage).run()
            expected_calls = len(paths)
            assert execute.call_count == expected_calls
            # The existing large-run acknowledgment is per resolved settings.
            acknowledgment = next(c for c in app.checkbox if c.label.startswith("I understand"))
            acknowledgment.check().run()
            app.button(key="run_simulation").click().run()
            assert not app.exception and not app.error and execute.call_count == expected_calls + 1
            run = app.session_state["completed_run"]
            expected = copy.deepcopy(spec)
            expected["base"]["state_storage"] = storage
            assert run.config == ExperimentConfig.from_dict(expected).to_dict()
            compare_runs(reference, run.path)
            paths.append(str(run.path))
            saved_bytes = run.files["trajectories.csv"]
            app.selectbox(key="method").set_value("DOP853").run()
            app.selectbox(key="risk_evaluator").set_value("blocked").run()
            app.number_input(key="rtol").set_value(1e-9).run()
            app.number_input(key="atol").set_value(1e-11).run()
            app.radio(key="plot_metric").set_value("Risk minus floor").run()
            app.radio(key="plot_scale").set_value("Log-log").run()
            app.download_button(key="figure_png").click().run()
            app.selectbox(key="download_artifact").set_value("solver_diagnostics.csv").run()
            app.download_button(key="artifact_download").click().run()
            app.button(key="prepare_zip").click().run()
            assert app.session_state["archive_bytes"].startswith(b"PK")
            assert app.session_state["completed_run"].files["trajectories.csv"] == saved_bytes
            assert execute.call_count == expected_calls + 1
            app.selectbox(key="method").set_value("RK45")
            app.selectbox(key="risk_evaluator").set_value("auto")
            app.number_input(key="rtol").set_value(1e-8)
            app.number_input(key="atol").set_value(1e-10).run()
        assert not app.exception and not app.error
    return dict(execution_count=execute.call_count, runs=paths,
                matched_backend=True, numerical_and_plot_edits_did_not_simulate=True)


def comparison_figure(retained, stream, output):
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(11, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    colors = {0.1: "#0072B2", 0.35: "#D55E00", 0.6: "#009E73"}
    for storage, path, style in (("retained", retained, "-"), ("stream", stream, "--")):
        raw = read_frame(path / "trajectories.csv")
        raw["absolute_bias"] = raw.bias_mismatch.abs()
        for beta, group in raw.groupby("beta"):
            mean = group.groupby("time")[["population_risk", "absolute_bias"]].mean()
            for ax, field in zip(axes, ("population_risk", "absolute_bias")):
                visible = (mean.index > 0) & (mean[field] > 0)
                ax.plot(mean.index[visible], mean[field][visible], linestyle=style, color=colors[beta],
                        label=f"β={beta:g} · {storage}", linewidth=1.6)
    floor = float(raw.rank_floor.iloc[0])
    axes[0].axhline(floor, color="black", linestyle=":", label=f"Common floor: {floor:.6f}")
    for ax, label in zip(axes, ("Mean population risk", "Mean absolute bias mismatch")):
        ax.set(xscale="log", yscale="log", xlabel="GF time", ylabel=label)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("α + β = 0.7 · d=256, r=128, rs=32 · 3 paired initializations\nRK45 retained / streaming curves overlap at numerical precision")
    for extension in ("png", "pdf"):
        figure.savefig(output / f"retained_streaming_comparison.{extension}", dpi=180)
    figure.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/final_project_validation"))
    parser.add_argument("--repeats", type=int, default=3, help="Fresh-process timing repetitions, independent of model replicates")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--skip-ui", action="store_true", help="Skip AppTest when optional Streamlit dependencies are absent")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker), args.output), allow_nan=False))
        return

    import numpy as np
    import pandas as pd
    from src.experiment_config import ExperimentConfig

    args.output.mkdir(parents=True, exist_ok=False)
    spec = json.loads(CONFIG.read_text())
    verify_floors(ExperimentConfig.from_dict(spec)).to_csv(args.output / "rank_floors.csv", index=False)
    measurements = []
    for repeat in range(args.repeats):
        for storage in ("retained", "stream"):
            current = copy.deepcopy(spec)
            current["base"]["state_storage"] = storage
            path = args.output / f"{storage}-{repeat}"
            result = run_child(current, path)
            measurements.append(dict(storage=storage, timing_repeat=repeat, **result))
            print(f"{storage} repeat {repeat}: simulation {result['simulation_seconds']:.3f}s, "
                  f"simulation peak {result['simulation_peak_mib']:.1f} MiB", flush=True)
    pd.DataFrame(measurements).to_csv(args.output / "performance.csv", index=False)
    retained, stream = args.output / "retained-0", args.output / "stream-0"
    pairs = []
    for repeat in range(args.repeats):
        pair = compare_runs(args.output / f"retained-{repeat}", args.output / f"stream-{repeat}")
        pair["timing_repeat"] = repeat
        pairs.append(pair)
    differences = pd.concat(pairs, ignore_index=True)
    differences.to_csv(args.output / "paired_differences.csv", index=False)
    comparison_figure(retained, stream, args.output)
    # A tolerance-sensitivity check, not a claim of an exact reference solution.
    tight = copy.deepcopy(spec)
    tight["base"].update(rtol=1e-10, atol=1e-12, state_storage="stream")
    run_child(tight, args.output / "tighter-rk45")
    sensitivity = compare_runs(retained, args.output / "tighter-rk45", strict=False)
    sensitivity.to_csv(args.output / "tolerance_sensitivity.csv", index=False)
    original = read_frame(retained / "trajectories.csv")
    assert np.isfinite(original[["population_risk", "bias_mismatch"]]).all().all()
    assert original.gap_to_floor.min() >= -1e-12
    summary = dict(
        timing_repeats=args.repeats, model_replicates=spec["base"]["replicates"],
        conditions=3, saved_times=spec["base"]["n_time_points"], rows_per_run=len(original),
        maximum_risk_difference=float(differences.population_risk_difference.abs().max()),
        maximum_bias_difference=float(differences.bias_mismatch_difference.abs().max()),
        maximum_risk_tightening_difference=float(sensitivity.population_risk_difference.abs().max()),
        maximum_bias_tightening_difference=float(sensitivity.bias_mismatch_difference.abs().max()),
        minimum_gap_to_floor=float(original.gap_to_floor.min()), identical_solver_work=True,
        memory_scope="fresh process peak RSS including imports; simulation peak sampled before summaries/figures",
    )
    if not args.skip_ui:
        summary["ui"] = verify_ui(spec, args.output / "ui-runs", retained, stream)
    else:
        summary["ui"] = {"skipped": True}
    (args.output / "validation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
