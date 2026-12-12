"""Shared simulation, uncertainty and selection helpers for fixed-budget SGD.

The primary experiment is run through scripts.fixed_budget_primary.
"""
import hashlib
import json
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.stats import t

from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.metrics import rank_risk_floor
from src.sgd import SGDConfig, SGDStabilityError, batch_seed_sequences, solve_minibatch_sgd
from src.sgd_experiments import initial_state

THREAD_VARS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

def mean_interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        return (np.nan,) * 3
    mean = float(values.mean())
    half = float(t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean-half, mean+half


def rate_label(rate):
    """Use the same lossless filename suffix for writing and validating a rate."""
    return format(float(rate), ".17g").replace(".", "p")


def run_rate(spec, stage, rate, budgets, out):
    split = spec[stage]
    cfg = SimulationConfig(**{**spec["model"], "seed":split["init_seed"]})
    lam, teacher = make_diagonal_spectrum(cfg.d, cfg.beta, cfg.alpha, cfg.r)
    floor = rank_risk_floor(cfg.d, cfg.beta, cfg.alpha, cfg.rs, cfg.r)
    batch = spec["batch_size"]
    steps = max(budgets)//batch
    scfg = SGDConfig(learning_rate=float(rate), batch_size=batch, steps=steps, seed=split["data_seed"],
                     noise_std=0., save_every=1)
    records, raw, executions = [], [], []
    for rep in range(split["replicates"]):
        W, b, init_seed = initial_state(cfg,rep)
        sx,sn = batch_seed_sequences(scfg.seed,cfg.d,cfg.rs,rep)
        state_hash=hashlib.sha256(W.tobytes()+np.float64(b).tobytes()).hexdigest()
        identity = dict(stage=stage, learning_rate=float(rate), replicate=rep,
                        initial_seed_sequence=json.dumps(init_seed), data_seed_sequence=json.dumps(sx),
                        noise_seed_sequence=json.dumps(sn), initial_state_sha256=state_hash,
                        rank_floor=floor)
        endpoints={}; peak=0.; initial=None; last={}; failure_step=None; error=""
        def observe(step, risk, bias):
            nonlocal peak, initial, last
            peak=max(peak,risk)
            if initial is None: initial=risk
            last=dict(step=step,samples=step*batch,time=step*rate,population_risk=risk,
                      gap_to_floor=risk-floor,bias_mismatch=bias,peak_risk=peak)
            if step*batch in budgets:
                endpoints[step*batch]=last.copy()
            if step % spec["save_every"] == 0 or step*batch in budgets:
                raw.append({**identity,**last})
        tick=perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                solve_minibatch_sgd(W,b,lam,teacher,scfg,delta=cfg.delta,replicate=rep,
                                   risk_evaluator=cfg.risk_evaluator,observer=observe)
            except SGDStabilityError as exc:
                failure_step,error=exc.step,exc.reason
        elapsed=perf_counter()-tick
        if (failure_step is not None and last and last["step"] % spec["save_every"]
                and last["samples"] not in budgets):
            raw.append({**identity,**last})
        executions.append({**identity,"steps_planned":steps,"last_finite_step":last.get("step"),
                           "failure_step":failure_step,"error":error,"seconds":elapsed})
        for budget in budgets:
            endpoint=endpoints.get(budget)
            complete=endpoint is not None
            status=("exploding_finite" if endpoint["peak_risk"] > spec["explosion_factor"]*max(1.,initial)
                    else "stable_observed") if complete else "nonfinite"
            records.append({**identity,"sample_budget":budget,"steps_planned":budget//batch,
                            "status":status,"population_risk":endpoint["population_risk"] if complete else np.nan,
                            "gap_to_floor":endpoint["gap_to_floor"] if complete else np.nan,
                            "initial_risk":initial,"peak_risk":endpoint["peak_risk"] if complete else peak,
                            "failure_step":None if complete else failure_step,
                            "last_finite_step":budget//batch if complete else last.get("step"),
                            "error":"" if complete else error})
    label = rate_label(rate)
    directory=out/stage
    directory.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(directory/f"endpoints_{label}.csv",index=False)
    pd.DataFrame(executions).to_csv(directory/f"executions_{label}.csv",index=False)
    pd.DataFrame(raw).to_csv(directory/f"trajectories_{label}.csv.gz",index=False,compression="gzip")
    print(f"{stage}: h={rate:.7g}, {len(records)} endpoints, failures={sum(r['status']=='nonfinite' for r in records)}",flush=True)
    return records

def summarize(frame):
    rows=[]
    for (stage,budget,rate),g in frame.groupby(["stage","sample_budget","learning_rate"]):
        finite=np.isfinite(g.population_risk)
        stats=mean_interval(g.population_risk) if finite.all() else (np.nan,)*3
        rows.append(dict(stage=stage,sample_budget=budget,learning_rate=rate,n=len(g),n_completed=int(finite.sum()),
                         n_nonfinite=int(g.status.eq("nonfinite").sum()),n_exploding_finite=int(g.status.eq("exploding_finite").sum()),
                         mean_risk=stats[0],ci_low=stats[1],ci_high=stats[2],rank_floor=float(g.rank_floor.iloc[0]),
                         mean_gap=stats[0]-float(g.rank_floor.iloc[0])))
    return pd.DataFrame(rows)

def select_rates(summary):
    choices={}
    for budget,g in summary.groupby("sample_budget"):
        valid=g[(g.n_completed==g.n)&g.mean_risk.notna()].sort_values(["mean_risk","learning_rate"])
        if valid.empty:
            raise RuntimeError(f"No complete finite cohort at budget {budget}; inspect failures")
        choices[int(budget)]=float(valid.iloc[0].learning_rate)
    return choices
