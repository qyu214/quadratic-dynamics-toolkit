"""Post-pilot matched-trace isotropic control using the two archived centered reference cells."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from scripts.centered_sgd_pilot import THREAD_VARS, run_path, scaled_spectrum
from scripts.report_centered_sgd import contrast
from src.experiment_config import SimulationConfig
from src.experiments import _code_version, _save_json
from src.sgd_reliability import summarize_rate


D, RATES, REPS, HORIZON = 32, (.016, .032), 12, 256


def run(source, output):
    threads = {key: os.getenv(key) for key in THREAD_VARS}
    if any(value != "1" for value in threads.values()):
        raise ValueError("Set OpenBLAS, MKL, OMP and VECLIB thread counts to one")
    plan = json.loads((source/"plan.json").read_text())
    original = json.loads((source/"metadata.json").read_text())
    if (original["status"] != "complete" or plan["batch_size"] != 1 or plan["horizon"] != HORIZON
            or plan["replicates"] != REPS or plan["noise_std"] != 0):
        raise ValueError("Expected the complete online 256-sample pilot with 12 replicates")
    iso, = [SimulationConfig(**m) for m in plan["models"] if (m["d"], m["beta"]) == (D, 0.)]
    colored, = [SimulationConfig(**m) for m in plan["models"] if (m["d"], m["beta"]) == (D, .6)]
    color_lam, _ = scaled_spectrum(colored, 1.)
    scale = float(color_lam.sum()/D)
    ref = pd.read_csv(source/"runs.csv", converters={"lr": float})
    ref = ref.loc[(ref.d == D) & (ref.method == "centered") & ref.lr.isin(RATES)]
    if len(ref) != len(RATES)*2*REPS:
        raise ValueError("Missing original reference paths")

    output.mkdir(parents=True, exist_ok=False)
    control = dict(study="post-pilot matched-trace control", source_pilot=source.name,
                   source_code=original["code"], settings=iso.to_dict(), horizon=HORIZON,
                   method="centered", matrix_rates=RATES, matrix_rate_units="raw eta", batch_size=1,
                   noise_std=0., data_seed=plan["data_seed"], replicates=REPS,
                   covariance_scale=scale, teacher_scale=1/scale, target_trace=float(color_lam.sum()),
                   pairing="same W, standard Gaussian streams and normalized weighted teacher as source cells",
                   selection="both rates and dimension selected after primary pilot, reusing its seeds")
    _save_json(output/"plan.json", control)
    metadata = dict(status="running", code=_code_version(), python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, platform=platform.platform(),
                    blas_threads=threads, started=datetime.now(timezone.utc).isoformat())
    _save_json(output/"metadata.json", metadata)
    started = perf_counter()
    try:
        states, summaries = [], []
        for rate in RATES:
            for rep in range(REPS):
                path, record = run_path(iso, plan["data_seed"], "centered", rate, rep, HORIZON,
                                        covariance_scale=scale)
                states.extend(path)
                summaries.append(record)
        frame = pd.DataFrame(summaries).assign(covariance_scale=scale)
        frame.to_csv(output/"runs.csv", index=False)
        pd.DataFrame(states).assign(covariance_scale=scale).to_csv(output/"trajectories.csv.gz", index=False)
        pairs, cells = [], []
        for lr, cell in frame.groupby("lr"):
            for name, group in (("matched_trace_iso", cell),
                                ("unit_iso", ref.loc[(ref.lr == lr) & (ref.beta == 0.)]),
                                ("colored", ref.loc[(ref.lr == lr) & (ref.beta == .6)])):
                feature = group.filter(regex="^feature_").rename(columns=lambda key: key.removeprefix("feature_"))
                cells.append(dict(lr=lr, spectrum=name, **summarize_rate(feature.assign(replicate=group.replicate))))
                if name != "matched_trace_iso":
                    pairs.append(dict(lr=lr, contrast="matched_trace_iso_minus_"+name,
                                      **contrast(cell, group, paired=True)))
        pd.DataFrame(cells).to_csv(output/"rates.csv", index=False)
        pd.DataFrame(pairs).to_csv(output/"paired.csv", index=False)
        metadata.update(status="complete", paths=len(frame), finite_state_rows=len(states))
    except Exception as exc:
        metadata.update(status="failed", error=str(exc))
        raise
    finally:
        metadata["elapsed_seconds"] = perf_counter()-started
        _save_json(output/"metadata.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/centered_sgd_pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
