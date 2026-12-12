"""Experimental SGD/GF comparisons: python -m src.sgd_experiments --config FILE.

Separate from the validated GF CLI/UI. Reuses its model validation, solver,
initialization, risk, rank floors, summary statistics and plotting functions.
"""
import argparse
from dataclasses import dataclass, fields
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
import scipy

from .comparison import comparison_figure, summarize_results
from .dgps import initialize_bias, initialize_student, make_diagonal_spectrum
from .experiment_config import SimulationConfig
from .experiments import _code_version, _save_json
from .methods_optimized import solve_paper_population_gf_optimized
from .metrics import rank_risk_floor
from .sgd import SGDConfig, SGDStabilityError, batch_seed_sequences, solve_minibatch_sgd


MODEL_FIELDS = {f.name for f in fields(SimulationConfig)} - {
    "time_max", "time_grid", "time_start", "times", "n_time_points"}


def identifier(value, prefix):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return prefix + hashlib.sha256(canonical.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class SGDCondition:
    label: str
    config: SGDConfig


@dataclass(frozen=True)
class SGDExperimentConfig:
    study_id: str
    model: SimulationConfig
    conditions: tuple[SGDCondition, ...]

    @classmethod
    def from_dict(cls, spec):
        if not isinstance(spec, dict) or set(spec) - {"study_id", "model", "sgd"}:
            raise ValueError("SGD experiment accepts only study_id, model and sgd")
        study_id = spec.get("study_id", "sgd_experiment")
        if not isinstance(study_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", study_id):
            raise ValueError("Invalid study_id")
        model = spec.get("model", {})
        if not isinstance(model, dict) or set(model) - MODEL_FIELDS:
            raise ValueError("model accepts existing model/initialization/solver settings; time grids derive from SGD steps")
        entries = spec.get("sgd")
        if not isinstance(entries, list) or not entries:
            raise ValueError("sgd must be a nonempty array of SGD configurations")
        conditions, labels, ids, grids = [], {"GF"}, set(), []
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError("Each SGD condition must be an object")
            entry = dict(entry)
            label = entry.pop("label", f"SGD {i+1}")
            if not isinstance(label, str) or not label.strip() or label in labels:
                raise ValueError("Condition labels must be unique, nonempty, and different from GF")
            try:
                cfg = SGDConfig(**entry)
            except TypeError as exc:
                raise ValueError(f"Invalid SGD settings: {exc}") from exc
            cid = identifier(cfg.to_dict(), "sgd_")
            if cid in ids:
                raise ValueError("Duplicate SGD conditions; increase model.replicates instead")
            ids.add(cid)
            labels.add(label)
            conditions.append(SGDCondition(label, cfg))
            grids.append(cfg.saved_steps() * cfg.learning_rate)
        horizons = [g[-1] for g in grids]
        if not np.allclose(horizons, horizons[0], rtol=8*np.finfo(float).eps, atol=0):
            raise ValueError("All SGD comparisons must have the same steps * learning_rate (GF time horizon)")
        times = np.unique(np.concatenate(grids))
        try:
            validated = SimulationConfig(**{"d": 16, "rs": 4, **model},
                                         time_grid="explicit", times=times.tolist(), time_max=float(times[-1]))
        except TypeError as exc:
            raise ValueError(f"Invalid model settings: {exc}") from exc
        return cls(study_id, validated, tuple(conditions))

    def to_dict(self):
        return dict(study_id=self.study_id,
                    model={k: v for k, v in self.model.to_dict().items() if k in MODEL_FIELDS},
                    sgd=[{"label": c.label, **c.config.to_dict()} for c in self.conditions])

    def condition_id(self, condition):
        return identifier({"model": self.to_dict()["model"], "sgd": condition.config.to_dict()}, "sgd_")


def initial_state(cfg, replicate):
    """Exactly the existing Project 3 initialization stream, independent of SGD."""
    sequence = [cfg.seed, cfg.d, cfg.rs, replicate]
    rng = np.random.default_rng(np.random.SeedSequence(sequence))
    W = initialize_student(rng, cfg.d, cfg.rs, cfg.initialization_std)
    return W, initialize_bias(rng, cfg.bias_initialization), sequence


def simulate_sgd_experiment(spec):
    experiment = spec if isinstance(spec, SGDExperimentConfig) else SGDExperimentConfig.from_dict(spec)
    cfg = experiment.model
    lam, B = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    floor = rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r)
    rows, diagnostics = [], []
    for rep in range(cfg.replicates):
        W0, b0, seed_sequence = initial_state(cfg, rep)
        state_hash = hashlib.sha256(W0.tobytes() + np.float64(b0).tobytes()).hexdigest()
        identity = dict(study_id=experiment.study_id, alpha=cfg.alpha, beta=cfg.beta, d=cfg.d,
                        r=cfg.r, rs=cfg.rs, rank_floor=floor, replicate=rep, seed=cfg.seed,
                        seed_sequence=json.dumps(seed_sequence), initial_state_sha256=state_hash)

        def append(identity, times, risks, biases, steps, noise_std):
            for t, risk, e, step in zip(times, risks, biases, steps):
                rows.append({**identity, "time": float(t), "step": step,
                             "population_risk": float(risk), "bias_mismatch": float(e),
                             "gap_to_floor": float(risk-floor), "noise_std": noise_std,
                             "expected_noisy_loss": float(risk + noise_std**2 / 2),
                             "noisy_risk_floor": floor + noise_std**2 / 2})

        t, risks, biases, diag = solve_paper_population_gf_optimized(
            W0, b0, lam, B, cfg.build_times(), delta=cfg.delta, method=cfg.method,
            rtol=cfg.rtol, atol=cfg.atol, max_step=np.inf if cfg.max_step is None else cfg.max_step,
            first_step=cfg.first_step, risk_evaluator=cfg.risk_evaluator,
            state_storage=cfg.state_storage, return_diagnostics=True)
        if not np.isfinite(risks).all() or not np.isfinite(biases).all():
            raise RuntimeError("Nonfinite GF reference output")
        gf = {**identity, "condition_id": "gf_" + cfg.condition_id, "label": "GF", "algorithm": "GF",
              "learning_rate": None, "batch_size": None, "sgd_seed": None}
        append(gf, t, risks, biases, [None]*len(t), 0.)
        diagnostics.append({**gf, **diag})
        for condition in experiment.conditions:
            scfg = condition.config
            sx, sn = batch_seed_sequences(scfg.seed, cfg.d, cfg.rs, rep)
            sid = {**identity, "condition_id": experiment.condition_id(condition),
                   "label": condition.label, "algorithm": "SGD", "learning_rate": scfg.learning_rate,
                   "batch_size": scfg.batch_size, "sgd_seed": scfg.seed,
                   "data_seed_sequence": json.dumps(sx), "noise_seed_sequence": json.dumps(sn)}
            try:
                trajectory = solve_minibatch_sgd(W0, b0, lam, B, scfg, delta=cfg.delta,
                                                 replicate=rep, risk_evaluator=cfg.risk_evaluator)
            except SGDStabilityError as exc:
                raise SGDStabilityError(exc.step, f"{condition.label}, replicate {rep}: {exc.reason}") from exc
            append(sid, trajectory.times, trajectory.risks, trajectory.bias_mismatch,
                   trajectory.steps, scfg.noise_std)
            diagnostics.append({**trajectory.diagnostics, **sid})
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def paired_errors(raw):
    gf = raw[raw.algorithm == "GF"][["replicate", "time", "population_risk", "bias_mismatch"]]
    paired = raw[raw.algorithm == "SGD"].merge(gf, on=["replicate", "time"],
                                               suffixes=("", "_gf"), validate="many_to_one", how="left")
    if paired.population_risk_gf.isna().any():
        raise ValueError("Missing GF comparison times")
    paired["risk_error"] = paired.population_risk - paired.population_risk_gf
    paired["bias_error"] = paired.bias_mismatch - paired.bias_mismatch_gf
    return paired


def run_sgd_experiment(spec, output=None):
    experiment = spec if isinstance(spec, SGDExperimentConfig) else SGDExperimentConfig.from_dict(spec)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(output) if output else Path("results/sgd") / f"{experiment.study_id}-{stamp}"
    code = _code_version()
    output.mkdir(parents=True, exist_ok=False)
    _save_json(output / "config.json", experiment.to_dict() if isinstance(spec, SGDExperimentConfig) else spec)
    _save_json(output / "resolved_config.json", experiment.to_dict())
    _save_json(output / "conditions.json", [{"condition_id": "gf_"+experiment.model.condition_id,
                                              "label": "GF", "algorithm": "GF", **experiment.model.to_dict()}] +
               [{"condition_id": experiment.condition_id(c), "label": c.label, "algorithm": "SGD",
                 "model": experiment.model.to_dict(), **c.config.to_dict()} for c in experiment.conditions])
    metadata = dict(status="running", created_utc=stamp, experimental=True, code=code,
                    time_mapping="t = step * learning_rate; W step = h*rs, bias step = h/delta",
                    risk_convention="population_risk is noise-free excess risk; expected_noisy_loss adds noise_std^2/2",
                    sampling="fresh independent Gaussian mini-batches, no finite dataset or epochs",
                    initialization_rng="PCG64 / SeedSequence([model.seed,d,rs,replicate])",
                    batch_rng="PCG64 / SeedSequence([sgd.seed,d,rs,replicate,0x534744,stream]); stream 0=x, 1=noise",
                    pairing="identical initial states; same batch streams for equal SGD seed/d/rs/replicate; learning rates pair by iteration, not time",
                    uncertainty="pointwise t intervals across independent initialization AND batch/noise streams; one replicate has undefined uncertainty",
                    environment=dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                                     scipy=scipy.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
                    thread_environment={k: os.environ.get(k) for k in (
                        "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    _save_json(output / "metadata.json", metadata)
    start = perf_counter()
    try:
        raw, diagnostics = simulate_sgd_experiment(experiment)
        metadata["simulation_seconds"] = perf_counter() - start
        raw.to_csv(output / "trajectories.csv", index=False)
        diagnostics.to_csv(output / "solver_diagnostics.csv", index=False)
        paired_errors(raw).to_csv(output / "paired_errors.csv", index=False)
        summary, endpoints = summarize_results(raw)
        summary.to_csv(output / "summary.csv", index=False)
        endpoints.to_csv(output / "endpoints.csv", index=False)
        figures = output / "figures"
        figures.mkdir()
        for scale in ("linear", "loglog"):
            fig = comparison_figure(summary, scale)
            fig.axes[0].set(xlabel="GF time / SGD effective time t = k h", title="Experimental mini-batch SGD vs population GF")
            for line in fig.axes[0].lines:
                if line.get_label() == "GF":
                    line.set(color="black", linestyle="-.", linewidth=2.2, zorder=5)
            fig.axes[0].legend(title="Condition", fontsize=9)
            fig.supxlabel("Shading: pointwise 95% t intervals across initialization and batch/noise streams · dashed: rank floors", fontsize=8)
            for suffix in ("png", "pdf"):
                fig.savefig(figures / f"learning_curves_{scale}.{suffix}", dpi=180)
            fig.clear()
        metadata.update(status="complete", timepoint_rows=len(raw),
                        trajectory_count=experiment.model.replicates * (1 + len(experiment.conditions)))
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, SGDStabilityError):
            metadata["failure_step"] = exc.step
        raise
    finally:
        metadata["elapsed_seconds"] = perf_counter() - start
        _save_json(output / "metadata.json", metadata)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", help="Fresh directory; default results/sgd/<study>-<UTC timestamp>")
    parser.add_argument("--preview", action="store_true", help="Validate/resolve without drawing samples")
    args = parser.parse_args()
    try:
        spec = json.loads(Path(args.config).read_text())
        if args.preview:
            print(json.dumps(SGDExperimentConfig.from_dict(spec).to_dict(), indent=2, allow_nan=False))
        else:
            print(f"Saved experimental SGD/GF comparison to {run_sgd_experiment(spec, args.output)}")
    except (ValueError, FileExistsError, SGDStabilityError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
