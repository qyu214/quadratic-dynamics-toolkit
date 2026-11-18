"""Tune one Explorer optimizer for terminal population risk at a fixed sample budget.

Usage: python -m src.lr_tuner CONFIG [--output NEW_DIRECTORY]
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from math import exp, log, sqrt
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from .experiment_config import finite_number, positive_integer
from .experiments import _code_version, _save_json
from .optimizer_experiments import _statistics, run_experiment, validate
from .optimizers import OptimizerConfig


@dataclass(frozen=True)
class Search:
    initial_low: float = .002
    initial_high: float = .032
    min_lr: float = 1e-6
    max_lr: float = 4.
    factor: float = 4.
    max_candidates: int = 11
    refinements: int = 2
    stability_max_extra: int = 5
    stability_refinements: int = 2
    stability_fraction: float = .5

    def __post_init__(self):
        for key in ("initial_low", "initial_high", "min_lr", "max_lr", "factor", "stability_fraction"):
            finite_number(key, getattr(self, key), strict=True)
        if not self.min_lr <= self.initial_low < self.initial_high <= self.max_lr:
            raise ValueError("Require 0 < min_lr <= initial_low < initial_high <= max_lr")
        if self.factor <= 1 or self.stability_fraction > 1:
            raise ValueError("factor must exceed one and stability_fraction must be in (0,1]")
        positive_integer("max_candidates", self.max_candidates, minimum=3)
        for key in ("refinements", "stability_refinements", "stability_max_extra"):
            positive_integer(key, getattr(self, key), minimum=0)
        if midpoint(self.initial_low, self.initial_high) in (self.initial_low, self.initial_high):
            raise ValueError("initial rates must allow a distinct logarithmic midpoint")


def midpoint(low, high):
    """Avoid overflow/underflow in low*high."""
    return min(high, max(low, exp((log(low) + log(high)) / 2)))


def _nullable(x):
    return float(x) if np.isfinite(x) else None


def _estimate(values, n):
    mean, low, high, sd = _statistics(np.asarray(values), n)
    return dict(mean_risk=_nullable(mean), risk_low=_nullable(low), risk_high=_nullable(high), risk_sd=_nullable(sd))


def _wilson(count, n):
    z = norm.ppf(.975)
    p = count/n
    width = z * sqrt(p*(1-p)/n + (z/(2*n))**2)
    center = p + z*z/(2*n)
    scale = 1 + z*z/n
    lower = 0. if count == 0 else max(0., (center-width)/scale)
    upper = 1. if count == n else min(1., (center+width)/scale)
    return lower, upper


def neighbors(points, best):
    return [max((x for x in points if x < best), default=None),
            min((x for x in points if x > best), default=None)]


def threshold(points, fraction):
    """First sampled crossing of a predeclared observed bad-run fraction."""
    ordered = sorted(points)
    unstable = [x for x in ordered if points[x]["n_unstable"]/points[x]["n"] >= fraction]
    if not unstable:
        return "right_censored", [ordered[-1], None]
    upper = unstable[0]
    lower = max((x for x in ordered if x < upper), default=None)
    if any(x > upper and x not in unstable for x in ordered):
        return "nonmonotone", [lower, upper]
    return ("bracketed_observed" if lower is not None else "left_censored"), [lower, upper]


def search_rates(settings, evaluate):
    """Run two bounded searches on shared evaluations. evaluate(lr, reason) returns an outcome row."""
    points, history = {}, []
    def visit(lr, reason):
        if lr in points:
            return False
        points[lr] = evaluate(lr, reason)
        eligible = [r for r in points if points[r]["mean_risk"] is not None]
        best = min(eligible, key=lambda r: (points[r]["mean_risk"], r)) if eligible else None
        history.append(dict(reason=reason, lr=lr, evaluated_range=[min(points), max(points)],
                            incumbent=best, incumbent_neighbors=neighbors(points,best) if best is not None else [None,None],
                            empirical_threshold=threshold(points, settings.stability_fraction)[1]))
        return True

    for lr in (settings.initial_low, midpoint(settings.initial_low, settings.initial_high), settings.initial_high):
        visit(lr, "initial")

    # Separate allowance for empirically detecting failures, even if risk already has an interior min.
    # Do this before risk refinement: any better complete-cohort observation still competes for best.
    refinements = 0
    for _ in range(settings.stability_max_extra):
        status, (left, right) = threshold(points, settings.stability_fraction)
        if status == "nonmonotone":
            break
        if right is None:
            target = min(settings.max_lr, max(points)*settings.factor)
        elif left is None:
            target = max(settings.min_lr, min(points)/settings.factor)
        elif refinements < settings.stability_refinements:
            target = midpoint(left, right)
            refinements += 1
        else:
            break
        if not visit(target, "stability_probe"):
            break

    remaining = settings.max_candidates - 3
    rounds = 0
    while True:
        eligible = [r for r in sorted(points) if points[r]["mean_risk"] is not None]
        if not eligible:
            best = None
            targets = [max(settings.min_lr, min(points)/settings.factor)]
            reason = "seek_complete_cohort"
        else:
            best = min(eligible, key=lambda r: (points[r]["mean_risk"], r))
            ties = [r for r in eligible if points[r]["mean_risk"] == points[best]["mean_risk"]]
            targets = []
            if min(points) in ties and min(points) > settings.min_lr:
                targets.append(max(settings.min_lr, min(points)/settings.factor))
            if max(points) in ties and max(points) < settings.max_lr:
                targets.append(min(settings.max_lr, max(points)*settings.factor))
            reason = "expand_risk_boundary"
            if not targets and rounds < settings.refinements and len(ties) == 1:
                # A hard search limit gives only one neighbor; refine toward it.
                targets = [midpoint(min(x,best), max(x,best)) for x in neighbors(points,best) if x is not None]
                reason = "local_refinement"
        targets = [r for r in targets if r not in points]
        if not targets:
            risk_stop = "no_distinct_target"
            if not eligible:
                risk_stop = "min_lr"
            elif len(ties) > 1:
                risk_stop = "tied_on_grid"
            elif rounds == settings.refinements:
                risk_stop = "refinements_complete"
            break
        if not remaining:
            risk_stop = "candidate_cap"
            break
        attempted = targets[:remaining]
        for target in attempted:
            remaining -= visit(target, reason)
        if reason == "local_refinement" and len(attempted) == len(targets):
            rounds += 1

    st_status, st_bracket = threshold(points, settings.stability_fraction)
    left, right = st_bracket
    if st_status == "nonmonotone":
        st_stop = "observed_reversal"
    elif right is None:
        st_stop = "max_lr" if left == settings.max_lr else "probe_budget"
    elif left is None:
        st_stop = "min_lr" if right == settings.min_lr else "probe_budget"
    else:
        st_stop = "observed_interval"
    bracket = neighbors(points,best) if best is not None else [None,None]
    if best is None:
        risk_status = "no_complete_cohort"
    elif len(ties) > 1:
        risk_status = "tied_on_grid"
    elif best == settings.min_lr or best == settings.max_lr:
        risk_status = "hard_boundary"
    elif None in bracket:
        risk_status = "unresolved_boundary"
    elif any(points[r]["mean_risk"] is None for r in bracket):
        risk_status = "failure_limited"
    else:
        risk_status = "bracketed_observed"
    result = dict(best_lr=best, risk_status=risk_status, risk_bracket=bracket,
                  risk_ties=ties if best is not None else [], risk_candidates_used=settings.max_candidates-remaining,
                  risk_candidate_cap=settings.max_candidates, risk_stop=risk_stop,
                  risk_refinements_completed=rounds,
                  stability_status=st_status, stability_bracket=st_bracket, stability_stop=st_stop,
                  stability_probe_count=sum(h["reason"]=="stability_probe" for h in history),
                  n_tuning_rates=len(points), evaluated_range=[min(points),max(points)])
    return result, history


DEFAULTS = dict(sample_budget=128, batch_size=1, noise_std=0., bias_lr_ratio=None,
                heldout_neighbors=True)
SPLITS = dict(tuning=dict(init_seed=1101,data_seed=2201,replicates=4),
              heldout=dict(init_seed=1102,data_seed=2202,replicates=8))


def _experiment(cfg, phase, rate):
    split = cfg[phase]
    optimizer = dict(cfg["optimizer"], label="candidate", lr=rate, batch_size=cfg["batch_size"])
    if cfg["bias_lr_ratio"] is not None:
        optimizer["bias_lr"] = rate*cfg["bias_lr_ratio"]
    steps = cfg["sample_budget"]//cfg["batch_size"]
    return dict(study_id="lr_tuner_"+phase, model=dict(cfg["model"], seed=split["init_seed"],
                replicates=split["replicates"]), data_seed=split["data_seed"], noise_std=cfg["noise_std"],
                protocol="samples", budget=cfg["sample_budget"], save_every=max(1,steps),
                optimizers=[optimizer])


def resolve(spec):
    keys = set(DEFAULTS) | set(SPLITS) | {"model","optimizer","search"}
    if not isinstance(spec, dict) or set(spec)-keys:
        raise ValueError("Unknown LR tuner fields")
    cfg = {**DEFAULTS, **spec}
    cfg.setdefault("model", {})
    cfg.setdefault("optimizer", {"algorithm":"sgd"})
    for key in ("model","optimizer","search","tuning","heldout"):
        if key in cfg and not isinstance(cfg[key],dict):
            raise ValueError(f"{key} must be an object")
    configs = cfg["optimizer"], cfg["model"]
    if set(configs[0]) & {"lr","label","batch_size"} or set(configs[1]) & {"replicates","seed"}:
        raise ValueError("Rate, batch, labels and seed splits are managed by the tuner")
    for split, defaults in SPLITS.items():
        values = {**defaults, **cfg.get(split,{})}
        if set(values)!=set(defaults):
            raise ValueError(f"Invalid {split} fields")
        for key, value in values.items():
            positive_integer(key, value, minimum=2 if key=="replicates" else 0)
        cfg[split] = values
    if any(cfg["tuning"][role] == cfg["heldout"][role] for role in ("init_seed", "data_seed")):
        raise ValueError("Use distinct tuning and held-out seed roots for each seed role")
    if not isinstance(cfg["heldout_neighbors"],bool):
        raise ValueError("heldout_neighbors must be a boolean")
    if cfg["bias_lr_ratio"] is not None:
        finite_number("bias_lr_ratio", cfg["bias_lr_ratio"])
        if "bias_lr" in cfg["optimizer"]:
            raise ValueError("Choose optimizer.bias_lr or bias_lr_ratio")
    positive_integer("sample_budget",cfg["sample_budget"])
    positive_integer("batch_size",cfg["batch_size"])
    try:
        settings = Search(**cfg.get("search",{}))
    except TypeError as exc:
        raise ValueError("Unknown search fields") from exc
    cfg["search"] = vars(settings).copy()
    reference = validate(_experiment(cfg, "tuning", settings.max_lr))
    # Pin the Explorer defaults for replay, leaving only trial-specific fields dynamic.
    cfg["model"] = {key: value for key, value in reference["model"].items()
                    if key not in ("seed", "replicates")}
    trial_fields = {"label", "lr", "batch_size"}
    # Explorer resolves model defaults on every entry. Only explicit per-entry
    # model overrides belong in this tuner's single optimizer specification.
    trial_fields.update(k for k in ("centering_mode", "bias_initialization") if k not in cfg["optimizer"])
    if cfg["bias_lr_ratio"] is not None:
        trial_fields.add("bias_lr")
    cfg["optimizer"] = {key: value for key, value in reference["optimizers"][0].items()
                        if key not in trial_fields}
    return cfg


def run_tuner(spec, output):
    cfg = resolve(spec)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output/"input_config.json", spec)
    _save_json(output/"config.json", cfg)
    settings = OptimizerConfig(**{k: v for k, v in cfg["optimizer"].items()
                                  if k not in ("centering_mode", "bias_initialization")})
    directions = {
        "sgd": "mini-batch average sample gradient",
        "momentum": "unnormalized momentum buffer with configured Nesterov treatment",
        "polar": "canonical SVD polar direction of the configured EMA/Nesterov matrix, times shape scale",
        "muon": "finite Newton–Schulz direction of the configured EMA/Nesterov matrix, times shape scale",
    }
    meta = dict(status="running", code=_code_version(),
                matrix_rate_units=directions[settings.algorithm],
                matrix_rate_definition="W_next=(1-lr*weight_decay)*W-lr*direction",
                bias_policy={"rule": settings.bias_rule, "ratio_to_matrix_lr": cfg["bias_lr_ratio"],
                             "fixed_bias_lr": settings.bias_lr if cfg["bias_lr_ratio"] is None else None},
                bracket_interpretation="adjacent observed rates, not confidence intervals for a population optimum or threshold",
                objective="complete-cohort mean terminal noise-free population risk; finite explosions retained",
                threshold="first observed fraction >= stability_fraction of peak excursions or numerical failures",
                peak_rule="peak exact population risk > 10*max(1, initial risk), checked every update",
                intervals="pointwise 95% t for risk/paired differences and Wilson for event fraction; no adjustment for selection",
                heldout="frozen on tuning seeds; selected rate evaluated on fresh draws",
                heldout_neighbors=cfg["heldout_neighbors"])
    _save_json(output/"metadata.json", meta)
    rows = []
    per_rep = {}
    counter = Counter()

    def measure(phase, rate, reason):
        counter[phase] += 1
        folder = f"{phase}-{counter[phase]:03d}"
        experiment = _experiment(cfg, phase, rate)
        path = run_experiment(experiment, output/folder)
        runs = pd.read_csv(path/"runs.csv")
        raw = pd.read_csv(path/"trajectories.csv", converters={"population_risk":float})
        steps = experiment["budget"]//cfg["batch_size"]
        endpoints = raw.loc[raw.step==steps].set_index("replicate").population_risk
        n = cfg[phase]["replicates"]
        if len(runs)!=n or not runs.replicate.is_unique or not endpoints.index.is_unique:
            raise ValueError("Missing or duplicate trial records")
        counts = runs.status.value_counts().to_dict()
        n_unstable = n-counts.get("bounded_finite",0)
        low, high = _wilson(n_unstable,n)
        per_rep[(phase,rate)] = endpoints
        row = dict(phase=phase,lr=rate,bias_lr=experiment["optimizers"][0].get("bias_lr", settings.bias_lr),
                   reason=reason,bundle=folder,n=n,n_completed=len(endpoints),n_unstable=n_unstable,
                   instability_fraction=n_unstable/n,instability_low=low,instability_high=high,
                   finite_exploding=counts.get("exploding_finite",0),nonfinite=counts.get("nonfinite",0),
                   numerical_failure=counts.get("numerical_failure",0),**_estimate(endpoints,n))
        rows.append(row)
        pd.DataFrame(rows).to_csv(output/"candidates.csv",index=False)
        return row

    try:
        result, history = search_rates(Search(**cfg["search"]),lambda rate,reason: measure("tuning",rate,reason))
        _save_json(output/"search_history.json",history)
        _save_json(output/"selection.json",result)
        best = result["best_lr"]
        contrasts = []
        result["heldout"] = None
        if best is not None:
            adjacent = [x for x in result["risk_bracket"] if x is not None]
            result["heldout"] = measure("heldout",best,"frozen_selection")
            for neighbor in adjacent:
                phases = ["tuning"]
                if cfg["heldout_neighbors"]:
                    measure("heldout",neighbor,"prespecified_neighbor")
                    phases.append("heldout")
                for phase in phases:
                    difference = per_rep[phase,best] - per_rep[phase,neighbor]
                    n = cfg[phase]["replicates"]
                    stats = _estimate(difference.dropna(),n)
                    contrasts.append(dict(phase=phase,lr=best,neighbor_lr=neighbor,n=n,
                                          n_paired=difference.count(),difference=stats["mean_risk"],
                                          low=stats["risk_low"],high=stats["risk_high"]))
        pd.DataFrame(contrasts,columns=["phase","lr","neighbor_lr","n","n_paired","difference","low","high"]).to_csv(
            output/"paired_neighbors.csv",index=False)
        _save_json(output/"result.json",result)
        meta["status"] = "complete"
        return result
    except Exception as exc:
        meta.update(status="failed",error=str(exc))
        raise
    finally:
        _save_json(output/"metadata.json",meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--output", type=Path, help="New bundle directory (default: timestamp under results/lr-tuning)")
    args = parser.parse_args()
    output = args.output or Path("results/lr-tuning") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    result = run_tuner(json.loads(args.config.read_text()), output)
    print(json.dumps({"bundle": str(output.resolve()), "result": result}, indent=2))
