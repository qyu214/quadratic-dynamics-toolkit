"""Small Streamlit-independent adapters around the Phase 1 backend."""
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from io import BytesIO
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

from .comparison import comparison_figure
from .experiment_config import ExperimentConfig, SimulationConfig
from .experiments import run_experiment


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "experiments"
DEFAULTS = SimulationConfig(d=16, r=8, rs=4, time_max=10, n_time_points=41, replicates=2).to_dict()
INTEGER_FIELDS = {"d", "r", "rs", "replicates", "seed"}
SWEEP_FIELDS = ("alpha", "beta", "d", "r", "rs", "time_max", "initialization_std",
                "bias_initialization", "replicates", "seed")
TABLE_FIELDS = ("label", "alpha", "beta", "d", "r", "rs", "time_max",
                "initialization_std", "bias_initialization", "replicates", "seed")


def parameter_value(name, value):
    """Convert editor/text values without silently rounding integer settings."""
    if name == "bias_initialization":
        return str(value).strip()
    if name == "initialization_std" and str(value).strip() == "paper":
        return "paper"
    if name in INTEGER_FIELDS:
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(f"{name} needs an integer") from exc
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError(f"{name} needs an integer, not {value}")
        return int(number)
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} needs a number") from exc
    if isinstance(value, bool) or not math.isfinite(number):
        raise ValueError(f"{name} needs a finite number")
    return number


def sweep_values(parameter, text):
    if parameter not in SWEEP_FIELDS:
        raise ValueError(f"Unsupported sweep parameter: {parameter}")
    tokens = re.split(r"[,\n]", text.strip())
    if not tokens or any(not token.strip() for token in tokens):
        raise ValueError("Enter sweep values separated by commas or newlines, with no empty entries")
    return [parameter_value(parameter, token.strip()) for token in tokens]


def comparison_rows(table):
    """Blank cells inherit shared settings; entirely empty added rows are ignored."""
    rows = []
    for index, row in enumerate(table.to_dict(orient="records"), start=1):
        overrides = {}
        for name, value in row.items():
            if name not in TABLE_FIELDS:
                raise ValueError(f"Unknown comparison column: {name}")
            if value is None or pd.isna(value) or (isinstance(value, str) and not value.strip()):
                continue
            overrides[name] = str(value).strip() if name == "label" else parameter_value(name, value)
        if overrides:
            overrides.setdefault("label", f"Condition {index}")
            rows.append(overrides)
    return rows


def build_experiment(base, mode, *, study_id="research", workers=1,
                     parameter="beta", values="0.2, 0.35, 0.6", table=None,
                     relation="alpha+beta", c=0.7):
    spec = {"study_id": study_id, "base": dict(base), "workers": workers,
            "plot_scales": ["linear", "loglog"]}
    if mode == "Single simulation":
        spec["conditions"] = [{"label": "Simulation"}]
    elif mode == "Single-parameter sweep":
        spec["sweep"] = {"parameter": parameter, "values": sweep_values(parameter, values)}
    elif mode == "Constrained sweep":
        spec["constrained_sweep"] = {"relation": relation, "c": c,
                                     "beta_values": sweep_values("beta", values)}
    elif mode == "Custom comparison":
        if table is None:
            raise ValueError("Add at least one comparison condition")
        spec["conditions"] = comparison_rows(table)
    else:
        raise ValueError(f"Unknown experiment mode: {mode}")
    return ExperimentConfig.from_dict(spec)


def workload(experiment):
    """Conservative workload warnings, not runtime predictions or hard limits."""
    configs = [c.config for c in experiment.conditions]
    trajectories = sum(c.replicates for c in configs)
    rows = sum(c.replicates * c.n_time_points for c in configs)
    reasons = []
    if trajectories > 24:
        reasons.append(f"{trajectories} trajectories")
    if experiment.workers > 4:
        reasons.append("many worker processes")
    if any(c.d >= 256 or c.d * c.rs >= 16384 for c in configs):
        reasons.append("large student matrices")
    if any(c.time_max > 160 for c in configs):
        reasons.append("long integration time")
    if rows > 100_000 or any(c.d * c.rs * c.n_time_points * experiment.workers > 10_000_000 for c in configs):
        reasons.append("high result/solver memory use")
    effort = sum(c.replicates * c.d * c.rs**2 * c.time_max for c in configs)
    if effort > 500_000_000 and not reasons:
        reasons.append("substantial combined matrix work")
    return trajectories, rows, reasons


@dataclass
class SavedRun:
    path: Path
    summary: pd.DataFrame
    endpoints: pd.DataFrame
    config: dict
    metadata: dict
    files: dict[str, bytes]

    def archive(self):
        stream = BytesIO()
        with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
            for name, data in self.files.items():
                archive.writestr(name, data)
        return stream.getvalue()


def read_result_csv(data, *, nrows=None):
    """Read saved CSV bytes without reinterpreting names or losing float precision.

    Names such as ``NA``, ``null`` and ``001`` are valid experiment/condition
    labels. Explicit text types preserve them while numeric missing values
    (for example one-replicate uncertainty) retain their NaN meaning.
    """
    float_columns = ("alpha", "beta", "time", "final_time", "rank_floor", "mean_risk", "sd_risk",
                     "mean_abs_bias", "mcse_risk", "mean_gap_to_floor", "ci95_low", "ci95_high",
                     "population_risk", "bias_mismatch", "gap_to_floor", "rhs_seconds",
                     "risk_seconds", "integration_seconds", "runtime_seconds")
    converters = {name: lambda value: float(value) if value else float("nan") for name in float_columns}
    return pd.read_csv(BytesIO(data), nrows=nrows, keep_default_na=False, converters=converters,
                       dtype={name: str for name in ("study_id", "condition_id", "label")})


def load_run(path):
    """Read a completed Phase 1 bundle. Loading never invokes the solver."""
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError("This run is incomplete or failed; select a completed run")
    names = ["config.json", "resolved_config.json", "conditions.json", "metadata.json",
             "trajectories.csv", "summary.csv", "endpoints.csv"]
    if (path / "solver_diagnostics.csv").exists():
        names.append("solver_diagnostics.csv")
    names += [str(p.relative_to(path)) for p in sorted((path / "figures").glob("learning_curves_*.*"))]
    files = {name: (path / name).read_bytes() for name in names}
    return SavedRun(path, read_result_csv(files["summary.csv"]),
                    read_result_csv(files["endpoints.csv"]),
                    json.loads(files["resolved_config.json"]), metadata, files)


def execute_experiment(experiment, output=None):
    """The only UI adapter that starts a simulation; saves through Phase 1."""
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        output = RESULTS_DIR / f"{experiment.study_id}-{stamp}"
    return load_run(run_experiment(experiment, output))


def figure_downloads(summary, scale, metric, *, show_floors=True, show_intervals=True):
    figure = comparison_figure(summary, scale, metric=metric, show_floors=show_floors,
                               show_intervals=show_intervals)
    try:
        data = {}
        for extension in ("png", "pdf"):
            stream = BytesIO()
            figure.savefig(stream, format=extension, dpi=180)
            data[extension] = stream.getvalue()
        return data
    finally:
        figure.clear()
