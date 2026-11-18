"""One independent check of four grid rates after the primary held-out comparisons."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest

from scripts.reliable_rate_pilot import (BUDGET, CONFIDENCE, RAW_COLUMNS, SPLITS, TARGET, THREAD_VARS,
                                         measure, study_plan)
from src.experiments import _code_version, _save_json


BOUNDARY_SPLIT = (49111, 49112, 24)
RATES = {
    "isotropic16": [.016 * np.sqrt(2), .032],
    "colored32": [.032, .032 * np.sqrt(2)],
}
N_RATES = sum(len(rates) for rates in RATES.values())


def simultaneous_summary(count, n):
    """Bonferroni two-sided Clopper–Pearson bounds for the four declared grid rates."""
    level = 1 - (1 - CONFIDENCE) / N_RATES
    ci = binomtest(count, n).proportion_ci(confidence_level=level, method="exact")
    evidence = "supported" if ci.low >= TARGET else "below_target" if ci.high < TARGET else "inconclusive"
    return dict(family_size=N_RATES, interval_level=level, simultaneous_low=ci.low,
                simultaneous_high=ci.high, simultaneous_evidence=evidence)


def run(out, primary):
    if any(os.getenv(k) != "1" for k in THREAD_VARS):
        raise ValueError("Set BLAS/OpenMP thread counts to one before running the study")
    if set(BOUNDARY_SPLIT[:2]).intersection(root for split in SPLITS.values() for root in split[:2]):
        raise ValueError("Follow-up seed roots must differ from every earlier root")
    before = json.loads((primary / "metadata.json").read_text())
    if before["status"] != "complete":
        raise ValueError("The primary pilot must finish before this holdout")
    plan = study_plan()
    evidence_files = ("frozen_screen.json", "heldout_roles.csv", "plan.json", "metadata.json")
    primary_state = {name: sha256((primary / name).read_bytes()).hexdigest() for name in evidence_files}
    out.mkdir(parents=True, exist_ok=False)
    _save_json(out / "plan.json", dict(
        design="Four prespecified follow-up rates after both immediate neighbors met the "
               "primary held-out criterion. One new independent split. No further adaptation.",
        primary_sha256=primary_state, primary_code=before["code"], target=TARGET, horizon=BUDGET,
        initialization_seed=BOUNDARY_SPLIT[0], data_seed=BOUNDARY_SPLIT[1], replicates=BOUNDARY_SPLIT[2],
        rates=RATES, case_settings={case: plan["conditions"][case]["model"] for case in RATES},
        reliability_rule=plan["reliability_rule"], delta=plan["delta"], batch_size=1,
        path_cap=N_RATES * BOUNDARY_SPLIT[2], wall_cap_seconds=60,
        pointwise="One-sided and two-sided Clopper–Pearson bounds at 95% for each rate.",
        simultaneous="Bonferroni equal-tailed Clopper–Pearson intervals at 98.75% per rate "
                     "for at least 95% joint coverage across the four follow-up rates."))
    started = perf_counter()
    meta = dict(status="running", code=_code_version(), created=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                pandas=pd.__version__, scipy=scipy.__version__, blas_environment={k: os.getenv(k) for k in THREAD_VARS})
    _save_json(out / "metadata.json", meta)
    try:
        trials, rates = [], []
        with gzip.open(out / "trajectories.csv.gz", "wt", newline="", encoding="utf-8", compresslevel=6) as raw:
            writer = csv.writer(raw)
            writer.writerow(RAW_COLUMNS)
            for case, values in RATES.items():
                paths, summaries = measure(out, case, plan["conditions"][case], "boundary_check", values,
                                           writer, started + 60., split_settings=BOUNDARY_SPLIT)
                trials.extend(paths)
                for row in summaries:
                    rates.append({**row, **simultaneous_summary(row["successes"], row["n"])})
        pd.DataFrame(trials).to_csv(out / "runs.csv", index=False)
        pd.DataFrame(rates).to_csv(out / "rates.csv", index=False)
        meta.update(status="complete", trajectories=len(trials), elapsed_seconds=perf_counter()-started)
    except Exception as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        _save_json(out / "metadata.json", meta)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=Path("results/reliable_rate_pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.output, args.primary))
