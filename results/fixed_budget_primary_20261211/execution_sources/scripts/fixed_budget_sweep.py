"""Pilot-selected fixed-sample-budget SGD rates with independent validation.

Reuses src.sgd without changing the model or update. Each rate uses one nested
sample stream per replicate, so budget endpoints are repeated measurements.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import scipy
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


def validate_spec(spec):
    cfg = SimulationConfig(**spec["model"])
    budgets = spec["sample_budgets"]
    batch = spec["batch_size"]
    if not isinstance(batch, int) or batch < 1:
        raise ValueError("batch_size must be a positive integer")
    if budgets != sorted(set(budgets)) or any(not isinstance(n, int) or n < batch or n % batch for n in budgets):
        raise ValueError("Budgets must be increasing unique multiples of batch_size")
    rates = spec["pilot_rates"]
    if rates != sorted(set(rates)) or any(not np.isfinite(h) or h <= 0 for h in rates):
        raise ValueError("Rates must be increasing unique positive finite values")
    for stage in ("pilot", "validation"):
        if spec[stage]["replicates"] < 2:
            raise ValueError("At least two independent replicates are required")
    if set((spec["pilot"]["init_seed"], spec["pilot"]["data_seed"])) & set((spec["validation"]["init_seed"],spec["validation"]["data_seed"])):
        raise ValueError("Pilot and validation seed roots must be disjoint")
    return cfg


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
        if failure_step is not None and last and last["step"] % spec["save_every"]:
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
    label=format(float(rate),".17g").replace(".","p")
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


def freeze_selection(summary):
    selected=select_rates(summary)
    frozen=[]
    for budget,winner in selected.items():
        rates=sorted(summary.loc[summary.sample_budget==budget,"learning_rate"].tolist())
        i=rates.index(winner)
        neighbors=rates[max(0,i-1):min(len(rates),i+2)]
        frozen.append(dict(sample_budget=budget,selected_rate=winner,validation_rates=neighbors,
                           boundary_winner=i in (0,len(rates)-1)))
    return frozen


def plot_results(out,summary,frozen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.2),layout="constrained")
    for ax,choice in zip(axes,frozen):
        budget=choice["sample_budget"]
        g=summary[(summary.stage=="pilot")&(summary.sample_budget==budget)]
        good=g.mean_risk.notna()
        ax.plot(g.loc[good,"learning_rate"],g.loc[good,"mean_risk"],".-",color="0.65",label=f"Pilot ({int(g.n.iloc[0])} seeds)")
        bad=~good
        if bad.any():
            ax.scatter(g.loc[bad,"learning_rate"],[.95]*int(bad.sum()),transform=ax.get_xaxis_transform(),
                       marker="x",color="#a1262e",label="Incomplete pilot cohort")
        v=summary[(summary.stage=="validation")&(summary.sample_budget==budget)]
        good=v.mean_risk.notna()
        ax.errorbar(v.loc[good,"learning_rate"],v.loc[good,"mean_risk"],
                    yerr=np.array([v.loc[good,"mean_risk"]-v.loc[good,"ci_low"],v.loc[good,"ci_high"]-v.loc[good,"mean_risk"]]),
                    fmt="o",capsize=3,color="#1b6194",label=f"Validation ({int(v.n.iloc[0])} seeds; 95% t CI)")
        ax.axvline(choice["selected_rate"],ls=":",color="#1b6194")
        ax.axhline(float(g.rank_floor.iloc[0]),color="#66824e",ls="--",lw=1,label="Rank floor")
        ax.set(xscale="log",xlabel="Learning rate h",ylabel="Population risk",title=f"N = {budget:,}")
        # Keep failed or extremely explosive pilot cohorts visible as markers,
        # while retaining all finite values in tables.
        ax.set_xlim(float(g.learning_rate.min())*.8,float(g.learning_rate.max())*1.15)
        ax.set_yscale("log");ax.grid(alpha=.15)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,fontsize=8)
    fig.savefig(out/"learning_rates.png",dpi=180)
    fig.savefig(out/"learning_rates.pdf")
    plt.close(fig)


def analyze(out,frozen):
    frames=[pd.read_csv(p) for stage in ("pilot","validation") for p in sorted((out/stage).glob("endpoints_*.csv"))]
    frame=pd.concat(frames,ignore_index=True)
    frame.to_csv(out/"endpoints.csv",index=False)
    summary=summarize(frame)
    summary.to_csv(out/"summary.csv",index=False)
    paired=[]
    for choice in frozen:
        budget=choice["sample_budget"]; rate=choice["selected_rate"]
        g=frame[(frame.stage=="validation")&(frame.sample_budget==budget)]
        reference=g[np.isclose(g.learning_rate,rate,rtol=1e-14)].set_index("replicate").population_risk
        for other,vals in g.groupby("learning_rate"):
            diffs=vals.set_index("replicate").population_risk-reference
            stats=mean_interval(diffs)
            paired.append(dict(sample_budget=budget,selected_rate=rate,comparison_rate=other,n=len(diffs),
                               n_paired=int(np.isfinite(diffs).sum()),mean_difference=stats[0],ci_low=stats[1],ci_high=stats[2]))
    pd.DataFrame(paired).to_csv(out/"paired_validation.csv",index=False)
    plot_results(out,summary,frozen)
    return summary


def run(spec,out):
    validate_spec(spec)
    if any(os.environ.get(k)!="1" for k in THREAD_VARS):
        raise ValueError("Set all four BLAS/OpenMP thread variables to 1; see docs/EXPERIMENT_C.md")
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"config.json",spec)
    start=perf_counter()
    # Probe before expanding: use independent timing seeds, two short trajectories.
    probe=json.loads(json.dumps(spec));probe["pilot"]={"replicates":2,"init_seed":2026121191,"data_seed":2026121192}
    timing=out/"runtime_probe";timing.mkdir()
    run_rate(probe,"pilot",.002,[128*64],timing)
    times=pd.concat([pd.read_csv(p) for p in (timing/"pilot").glob("executions_*.csv")])
    per_update=float(np.median(times.seconds/64))
    # Conservative trajectory cost bound before observed local refinements.
    upper_rates=len(spec["pilot_rates"])+2*len(spec["sample_budgets"])
    upper_updates=(upper_rates*spec["pilot"]["replicates"]+3*len(spec["sample_budgets"])*spec["validation"]["replicates"])*max(spec["sample_budgets"])/spec["batch_size"]
    projection=per_update*upper_updates
    write_json(out/"runtime_projection.json",dict(seconds_per_update=per_update,upper_updates=upper_updates,projected_trajectory_seconds=projection,
               excludes="imports, plotting and disk output",timing_repeats=2))
    if projection>spec["max_projected_seconds"]:
        raise RuntimeError("Runtime projection exceeds configured limit; retain probe and revise plan")
    print(f"Projected upper trajectory cost: {projection:.1f} s",flush=True)
    records=[]
    for rate in spec["pilot_rates"]:
        records.extend(run_rate(spec,"pilot",rate,spec["sample_budgets"],out))
    initial=summarize(pd.DataFrame(records));winners=select_rates(initial)
    refinements=set()
    rates=spec["pilot_rates"]
    for rate in winners.values():
        i=rates.index(rate)
        if i>0: refinements.add(float(np.sqrt(rates[i-1]*rate)))
        if i<len(rates)-1: refinements.add(float(np.sqrt(rate*rates[i+1])))
    write_json(out/"refinement_plan.json",dict(initial_winners=winners,rates=sorted(refinements),
               rule="One geometric midpoint on either side of each initial pilot winner; same pilot seeds"))
    for rate in sorted(refinements):
        records.extend(run_rate(spec,"pilot",rate,spec["sample_budgets"],out))
    frozen=freeze_selection(summarize(pd.DataFrame(records)))
    write_json(out/"frozen_selection.json",dict(created_utc=datetime.now(timezone.utc).isoformat(),choices=frozen,
               selection="Smallest pilot full-cohort mean risk; missing endpoint makes a rate ineligible; finite excursions remain scored",
               validation="Frozen selected rate and its adjacent tested rates, evaluated on independent initialization/data seeds"))
    # Reuse prefixes; a rate is run only to the longest budget requiring it.
    rates_to_budgets={}
    for row in frozen:
        for rate in row["validation_rates"]:
            rates_to_budgets.setdefault(rate,[]).append(row["sample_budget"])
    for rate,budgets in sorted(rates_to_budgets.items()):
        run_rate(spec,"validation",rate,sorted(budgets),out)
    summary=analyze(out,frozen)
    executions=pd.concat([pd.read_csv(p) for stage in ("pilot","validation") for p in (out/stage).glob("executions_*.csv")])
    executions.to_csv(out/"executions.csv",index=False)
    paths=[Path(__file__),Path("src/sgd.py"),Path("src/sgd_experiments.py"),Path("src/dgps.py"),Path("src/risk.py"),Path("src/metrics.py")]
    write_json(out/"metadata.json",dict(status="complete",created_utc=datetime.now(timezone.utc).isoformat(),
              python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
              thread_environment={k:os.environ.get(k) for k in THREAD_VARS},elapsed_seconds=perf_counter()-start,
              unique_sgd_trajectories=len(executions),timing_trajectories=2,endpoint_evaluations=int(summary.n.sum()),
              failed_trajectories=int(executions.failure_step.notna().sum()),
              source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              uncertainty="Pointwise 95% Student t intervals over independent replicates, conditional on frozen pilot selection; budget endpoints and rates share streams",
              classification="At every update: nonfinite stops; otherwise peak risk > explosion_factor * max(1, initial risk) is exploding_finite; stable_observed is finite-window only"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/final_sgd_budget.json"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(json.loads(args.config.read_text()),args.output)
