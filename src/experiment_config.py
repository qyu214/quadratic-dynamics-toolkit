"""Validated Phase 1 settings for commuting quadratic-network experiments."""
from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
import re

import numpy as np

from .methods_optimized import validate_numerical_options


def positive_integer(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def finite_number(name, value, *, minimum=0.0, strict=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or value < minimum
            or (strict and value == minimum)):
        relation = ">" if strict else ">="
        raise ValueError(f"{name} must be finite and {relation} {minimum}")
    return float(value)


@dataclass(frozen=True)
class SimulationConfig:
    alpha: float = 0.35
    beta: float = 0.35
    d: int = 32
    r: int | None = None
    rs: int = 8
    time_max: float = 40.0
    time_grid: str = "log"
    n_time_points: int = 61
    time_start: float = 0.02
    times: tuple[float, ...] | None = None
    initialization_std: str | float = "paper"
    bias_initialization: str = "normal"
    seed: int = 20261019
    replicates: int = 3
    delta: float = 0.05
    rtol: float = 1e-8
    atol: float = 1e-10
    max_step: float | None = None
    first_step: float | None = None
    method: str = "RK45"
    risk_evaluator: str = "auto"
    state_storage: str = "retained"

    def __post_init__(self):
        for name in ("d", "rs", "replicates"):
            positive_integer(name, getattr(self, name))
        validate_numerical_options(self.method, self.risk_evaluator, self.d, self.rs, self.state_storage)
        positive_integer("seed", self.seed, minimum=0)
        positive_integer("n_time_points", self.n_time_points, minimum=2)
        if self.r is None:
            object.__setattr__(self, "r", self.d)
        positive_integer("r", self.r)
        if self.r > self.d:
            raise ValueError("r must be <= d")
        for name in ("alpha", "beta", "time_max", "time_start", "delta", "rtol", "atol"):
            value = finite_number(name, getattr(self, name), strict=name not in ("alpha", "beta"))
            object.__setattr__(self, name, value)
        # SciPy otherwise silently clamps excessively small relative tolerances.
        if self.rtol < 100 * np.finfo(float).eps:
            raise ValueError("rtol is below SciPy's float64 minimum (100 * eps)")
        for name in ("max_step", "first_step"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, finite_number(name, value, strict=True))
        if self.first_step is not None and self.first_step > self.time_max:
            raise ValueError("first_step must be <= time_max")
        if self.initialization_std != "paper":
            object.__setattr__(self, "initialization_std", finite_number(
                "initialization_std", self.initialization_std, strict=True))
        if self.bias_initialization not in ("normal", "zero"):
            raise ValueError("bias_initialization must be 'normal' or 'zero'")
        if self.time_grid not in ("linear", "log", "explicit"):
            raise ValueError("time_grid must be 'linear', 'log', or 'explicit'")
        if self.time_grid == "log":
            if self.n_time_points < 3 or self.time_start >= self.time_max:
                raise ValueError("log grids need n_time_points >= 3 and time_start < time_max")
        if self.time_grid == "explicit":
            if not isinstance(self.times, (list, tuple)) or len(self.times) < 2:
                raise ValueError("explicit grids need a 'times' array with at least two entries")
            values = tuple(finite_number("times entry", t) for t in self.times)
            if values[0] != 0 or values[-1] != self.time_max or np.any(np.diff(values) <= 0):
                raise ValueError("times must increase strictly from 0 to time_max")
            object.__setattr__(self, "times", values)
            object.__setattr__(self, "n_time_points", len(values))
        elif self.times is not None:
            raise ValueError("set time_grid='explicit' when providing times")

    def build_times(self):
        if self.time_grid == "explicit":
            return np.asarray(self.times, dtype=float)
        if self.time_grid == "linear":
            return np.linspace(0.0, self.time_max, self.n_time_points)
        return np.r_[0.0, np.geomspace(self.time_start, self.time_max, self.n_time_points - 1)]

    def to_dict(self):
        return asdict(self)

    @property
    def condition_id(self):
        # Label/order do not influence seeds or grouping; every setting is retained.
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        # The prefix also prevents CSV readers from inferring a numeric ID.
        return "c_" + hashlib.sha256(canonical.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Condition:
    label: str
    config: SimulationConfig


CONSTRAINT_WEIGHTS = {"alpha+beta": 1, "alpha+2*beta": 2}


@dataclass(frozen=True)
class ConstrainedSweep:
    """A fixed linear spectral constraint, expanded before simulation."""
    relation: str
    c: float
    beta_values: tuple[float, ...]

    @classmethod
    def from_dict(cls, spec):
        if not isinstance(spec, dict) or set(spec) != {"relation", "c", "beta_values"}:
            raise ValueError("constrained_sweep needs exactly 'relation', 'c', and 'beta_values'")
        relation = spec["relation"]
        if not isinstance(relation, str) or relation not in CONSTRAINT_WEIGHTS:
            raise ValueError("constraint relation must be 'alpha+beta' or 'alpha+2*beta'")
        c = finite_number("constraint c", spec["c"])
        values = spec["beta_values"]
        if not isinstance(values, list) or not values:
            raise ValueError("beta_values must be a nonempty array")
        betas = tuple(finite_number("beta value", value) for value in values)
        if len(set(betas)) != len(betas):
            raise ValueError("beta_values must be unique; increase replicates instead")
        weight = CONSTRAINT_WEIGHTS[relation]
        for beta in betas:
            # Check the range before multiplication (also prevents overflow).
            if beta > c / weight:
                raise ValueError(f"beta={beta} exceeds c/{weight}={c/weight}; derived alpha would be negative")
        return cls(relation, c, betas)

    def conditions(self):
        weight = CONSTRAINT_WEIGHTS[self.relation]
        return [{"label": f"beta={beta}", "alpha": self.c - weight * beta, "beta": beta}
                for beta in self.beta_values]

    def to_dict(self):
        return {"relation": self.relation, "c": self.c, "beta_values": list(self.beta_values)}


@dataclass(frozen=True)
class ExperimentConfig:
    study_id: str
    conditions: tuple[Condition, ...]
    workers: int = 1
    plot_scales: tuple[str, ...] = ("linear", "loglog")
    # Provenance does not change the numerical meaning of expanded conditions.
    constrained_sweep: ConstrainedSweep | None = field(default=None, compare=False)

    @classmethod
    def from_dict(cls, spec):
        if not isinstance(spec, dict):
            raise ValueError("experiment must be a JSON object")
        unknown = set(spec) - {"study_id", "base", "conditions", "sweep", "constrained_sweep", "workers", "plot_scales"}
        if unknown:
            raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
        study_id = spec.get("study_id", "experiment")
        if not isinstance(study_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", study_id):
            raise ValueError("study_id must contain only letters, numbers, underscores, dots, or hyphens")
        workers = spec.get("workers", 1)
        positive_integer("workers", workers)
        scales = spec.get("plot_scales", ["linear", "loglog"])
        if (not isinstance(scales, (list, tuple)) or not scales
                or any(s not in ("linear", "loglog") for s in scales)
                or len(set(scales)) != len(scales)):
            raise ValueError("plot_scales must be a nonempty unique list of 'linear' and/or 'loglog'")
        base = spec.get("base", {})
        if not isinstance(base, dict):
            raise ValueError("base must be an object of simulation settings")
        if sum(name in spec for name in ("conditions", "sweep", "constrained_sweep")) > 1:
            raise ValueError("provide only one of conditions, sweep, or constrained_sweep")
        constrained = None
        if "constrained_sweep" in spec:
            constrained = ConstrainedSweep.from_dict(spec["constrained_sweep"])
            overrides = constrained.conditions()
        elif "sweep" in spec:
            sweep = spec["sweep"]
            if not isinstance(sweep, dict) or set(sweep) != {"parameter", "values"}:
                raise ValueError("sweep needs exactly 'parameter' and 'values'")
            parameter, values = sweep["parameter"], sweep["values"]
            if not isinstance(parameter, str) or parameter not in {f.name for f in fields(SimulationConfig)}:
                raise ValueError(f"Unknown sweep parameter: {parameter}")
            if not isinstance(values, list) or not values:
                raise ValueError("sweep values must be a nonempty array")
            overrides = [{"label": f"{parameter}={value}", parameter: value} for value in values]
        else:
            overrides = spec.get("conditions", [{}])
        if not isinstance(overrides, list) or not overrides:
            raise ValueError("conditions must be a nonempty array")
        conditions, identifiers, labels = [], set(), set()
        for i, override in enumerate(overrides):
            if not isinstance(override, dict):
                raise ValueError("each condition must be an object")
            settings = {**base, **override}
            label = settings.pop("label", f"condition {i + 1}")
            if not isinstance(label, str) or not label.strip() or label in labels:
                raise ValueError("condition labels must be nonempty and unique")
            try:
                config = SimulationConfig(**settings)
            except TypeError as exc:
                raise ValueError(f"Invalid settings for {label}: {exc}") from exc
            if config.condition_id in identifiers:
                raise ValueError("duplicate simulation conditions; increase replicates instead")
            conditions.append(Condition(label, config))
            identifiers.add(config.condition_id)
            labels.add(label)
        return cls(study_id, tuple(conditions), workers, tuple(scales), constrained)

    def input_dict(self):
        """Save the constraint recipe as well as the separate resolved config."""
        spec = self.to_dict()
        if self.constrained_sweep is not None:
            base = self.conditions[0].config.to_dict()
            base.pop("alpha")
            base.pop("beta")
            spec.pop("conditions")
            spec.update(base=base, constrained_sweep=self.constrained_sweep.to_dict())
        return spec

    def to_dict(self):
        """Fully expanded configuration, accepted by from_dict for replay."""
        return {
            "study_id": self.study_id, "workers": self.workers,
            "plot_scales": list(self.plot_scales),
            "conditions": [{"label": c.label, **c.config.to_dict()} for c in self.conditions],
        }
