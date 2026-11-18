"""Small finite-budget online-SGD rate study. Choose a fresh output directory."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


from src.optimizer_experiments import _statistics, run_experiment
from src.lr_tuner import run_tuner

DELTA = .05
SPECTRAL_SUM = .7
TUNE_SEEDS = (38001, 38002)
EVAL_SEEDS = (38003, 38004)
COST_SEEDS = (38005, 38006)
N_TUNE, N_EVAL = 3, 6
# The anchor runs first. Each subsequent change has a matched reference row.
CASES = [
    ("anchor", 32, 0., 1, 256, "standard"),
    ("isotropic16", 16, 0., 1, 256, "standard"),
    ("isotropic64", 64, 0., 1, 256, "standard"),
    ("colored32", 32, .6, 1, 256, "standard"),
    ("colored64", 64, .6, 1, 256, "standard"),
    ("longer", 32, .6, 1, 512, "standard"),
    ("batch8", 32, .6, 8, 256, "standard"),
    ("rescaled", 32, .6, 1, 256, "rescaled"),
]
THREAD_VARS = ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")


def model(d, beta, initialization):
    trace = float(np.sum(np.arange(1., d+1)**(-beta)))
    std = "paper" if initialization == "standard" else 1/np.sqrt(trace)
    return dict(d=d,r=8,rs=4,alpha=SPECTRAL_SUM-beta,beta=beta,
                initialization_std=std,bias_initialization="normal",risk_evaluator="auto")


def explorer_spec(settings, budget, batch, rates, seeds, reps):
    return dict(study_id="sgd_rate_pilot", model={**settings,"seed":seeds[0],"replicates":reps},
                protocol="samples",budget=budget,data_seed=seeds[1],noise_std=0.,
                save_every=max(1,budget//batch//16),
                optimizers=[dict(label=name,algorithm="sgd",lr=float(rate),
                                 bias_lr=float(rate)*(1/DELTA),weight_decay=0.,batch_size=batch)
                            for name,rate in rates.items()])


def benchmark(bundles):
    records = []
    for d in [16,32,64]:
        for batch in [1,8]:
            spec = explorer_spec(model(d,.6,"standard"),32*batch,batch,
                                 {"probe":.001},COST_SEEDS,3)
            bundle = bundles/f"cost_d{d}_b{batch}"
            run_experiment(spec,bundle)
            r = pd.read_csv(bundle/"runs.csv")
            if not r.status.eq("bounded_finite").all():
                raise RuntimeError("Timing probe failed")
            for i, time in enumerate(r.elapsed_seconds):
                records.append(dict(d=d,batch=batch,steps=32,replicate=i,seconds=time,
                                    seconds_per_update=time/32))
    return pd.DataFrame(records)


def tuner_spec(settings,budget,batch):
    return dict(model=settings,optimizer=dict(algorithm="sgd",weight_decay=0.),
                sample_budget=budget,batch_size=batch,noise_std=0.,bias_lr_ratio=1/DELTA,
                tuning=dict(init_seed=TUNE_SEEDS[0],data_seed=TUNE_SEEDS[1],replicates=N_TUNE),
                heldout=dict(init_seed=EVAL_SEEDS[0],data_seed=EVAL_SEEDS[1],replicates=N_EVAL),
                search=dict(initial_low=.001,initial_high=.016,min_lr=1/65536,max_lr=.512,
                            factor=2.,max_candidates=8,refinements=2,
                            stability_refinements=1,stability_max_extra=3,stability_fraction=.5))


def scale_rates(constant,d,beta,batch):
    trace = np.sum(np.arange(1.,d+1)**(-beta))
    # All share the same calibration at B=1, beta=0.
    return dict(inverse_d=constant/d, inverse_trace=constant/trace,
                sqrt_batch_trace=constant*np.sqrt(batch)/trace,
                linear_batch_trace=constant*batch/trace,
                saturated=constant*((34/32)*batch/(trace+batch+1)))


def ci(values):
    arr=np.asarray(values,dtype=float)
    if len(arr)!=N_EVAL or not np.isfinite(arr).all():
        return (np.nan,)*3
    return _statistics(arr, N_EVAL)[:3]


def evaluate_scales(bundles,name,settings,batch,budget,ch,constant):
    base = scale_rates(constant,settings["d"],settings["beta"],batch)
    rates={**base,"tuned":ch}
    unique={}
    for rate in rates.values():
        unique.setdefault(float(rate), f"rate_{len(unique)}")
    spec=explorer_spec(settings,budget,batch,{lab:r for r,lab in unique.items()},EVAL_SEEDS,N_EVAL)
    out=bundles/("scales_"+name)
    run_experiment(spec,out)
    raw=pd.read_csv(out/"trajectories.csv",converters={"population_risk":float,"gap_to_floor":float})
    ends=raw[raw.samples==budget]
    runs=pd.read_csv(out/"runs.csv")
    winner=ends[ends.label==unique[ch]].set_index("replicate")
    records=[]
    for key,rate in rates.items():
        label=unique[float(rate)]
        trial=runs[runs.label==label]
        assert len(trial)==N_EVAL
        group=ends[ends.label==label].set_index("replicate")
        paired=group.population_risk-winner.population_risk
        row=dict(case=name,rule=key,eta=rate,n=N_EVAL,n_endpoint=len(group),samples=budget,
                 updates=budget//batch,bundle="scales_"+name,label=label)
        for status in ["bounded_finite","exploding_finite","nonfinite","numerical_failure"]:
            row[status]=int(trial.status.eq(status).sum())
        for metric,vals in (("risk",group.population_risk),("gap",group.gap_to_floor),("risk_minus_tuned",paired)):
            row.update(dict(zip((metric,metric+"_low",metric+"_high"),ci(vals))))
        records.append(row)
    return records,len(unique)*N_EVAL


def save_figures(out,table,tuning,scale):
    fig=Figure(figsize=(11,7.3),layout="constrained")
    FigureCanvasAgg(fig)
    axes=fig.subplots(2,4,sharex=True)
    for ax,row in zip(axes.flat,table.itertuples()):
        case=tuning[(tuning.case==row.case) & (tuning.phase=="tuning")].drop_duplicates("lr")
        valid=(case.n_completed==case.n) & case.mean_risk.notna()
        risky=case.n_unstable>0
        # Show unscored outcomes above the panel at their actual tested rate.
        ax.scatter(case.loc[valid & ~risky,"lr"],case.loc[valid & ~risky,"mean_risk"],color="#14538b",s=25)
        ax.scatter(case.loc[valid & risky,"lr"],case.loc[valid & risky,"mean_risk"],color="#a35412",marker="^",s=32)
        ax.scatter(case.loc[~valid,"lr"],[.97]*int((~valid).sum()),transform=ax.get_xaxis_transform(),
                   color="#a22c33",marker="x",clip_on=False)
        ax.axvline(row.best_lr,ls=":",color="#14538b")
        values=case.loc[valid, "mean_risk"]
        if len(values) and values.min()>0 and values.max()>100*values.median():
            ax.set_yscale("log")
        ax.set(xscale="log", title=row.case, xlabel="Matrix rate η", ylabel="Tuning mean risk")
        ax.set_xlim(.8*tuning.lr.min(),1.25*tuning.lr.max())
        ax.grid(alpha=.18)
    fig.suptitle("Finite-budget SGD tuning",fontsize=14)
    fig.supxlabel("Dots: bounded. Triangles: complete cohort with finite growth. Crosses at top: incomplete cohort. Dotted line: selected rate.", fontsize=9)
    fig.savefig(out/"risk_profiles.png",dpi=150)
    fig.savefig(out/"risk_profiles.pdf")
    fig=Figure(figsize=(9.5,4.2),layout="constrained")
    FigureCanvasAgg(fig)
    ax=fig.subplots()
    colors={"inverse_d":"#2a4c8e","inverse_trace":"#d38c15","sqrt_batch_trace":"#a93b69","linear_batch_trace":"#20754b","saturated":"#603c90"}
    ix=np.arange(len(table))
    for i,(rule,color) in enumerate(colors.items()):
        frame=scale[scale.rule==rule].set_index("case").reindex(table.case)
        x=ix+(i-2)*.12
        valid=frame.risk_minus_tuned.notna()
        ax.errorbar(x[valid],frame.risk_minus_tuned[valid],
                    yerr=np.maximum(0,[frame.risk_minus_tuned[valid]-frame.risk_minus_tuned_low[valid],
                                    frame.risk_minus_tuned_high[valid]-frame.risk_minus_tuned[valid]]),
                    fmt="o",capsize=2,ms=4,color=color,label=rule.replace("_"," "))
        if (~valid).any():
            ax.scatter(x[~valid],[.97]*int((~valid).sum()),transform=ax.get_xaxis_transform(),marker="x",color=color)
    ax.axhline(0,color="gray",linewidth=.8)
    ax.set(xticks=ix,xticklabels=table.case,ylabel="Held-out risk minus tuned risk",
           title="Common calibration across dimensions, batches and initialization")
    ax.tick_params(axis="x",rotation=25)
    ax.legend(fontsize=8,ncol=2);ax.grid(axis="y",alpha=.2)
    fig.supxlabel("Approximate paired 95% t intervals over six evaluation seeds. A cross at the top marks missing endpoints.", fontsize=9)
    fig.savefig(out/"calibrated_scales.png",dpi=150)
    fig.savefig(out/"calibrated_scales.pdf")


def run(out, archive=False):
    if any(os.environ.get(name) != "1" for name in THREAD_VARS):
        raise ValueError("Run with one BLAS/OpenMP thread. See docs/LR_PILOT.md.")
    out.mkdir(parents=True,exist_ok=False)
    bundles=out/"bundles"
    bundles.mkdir()
    start=perf_counter()
    plan=dict(cases=[dict(zip(["case","d","beta","batch_size","sample_budget","initialization"],row)) for row in CASES],
              delta=DELTA, r=8,rs=4,spectral_sum=SPECTRAL_SUM,tuning_seeds=TUNE_SEEDS,
              heldout_seeds=EVAL_SEEDS,benchmark_seeds=COST_SEEDS,
              tuning_replicates=N_TUNE,heldout_replicates=N_EVAL,
              matrix_lr="eta",scalar_lr="eta / delta",noise_std=0.,
              starting_rates=[.001,.004,.016],time_cap_seconds=180.,
              calibration="c=32*best_eta at anchor; saturated numerator uses independent multiplier (34/32)c")
    (out/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    timing=benchmark(bundles)
    timing.to_csv(out/"runtime_probe.csv",index=False)
    worst_update=timing.groupby(["d","batch"]).seconds_per_update.median().max()
    max_paths=18;max_updates=18*32
    for _,d,beta,B,N,_ in CASES:
        # Risk plus stability candidate cap, 3 held-out neighbors/winner, distinct
        # scale rules plus possibly a separate selected rate at the same seeds.
        cap=11*N_TUNE+3*N_EVAL+(1+len(set(scale_rates(1.,d,beta,B).values())))*N_EVAL
        max_paths+=cap;max_updates+=cap*(N//B)
    if max_paths>650 or max_updates*worst_update>120:
        raise RuntimeError(f"Pilot projection exceeds budget: {max_paths} paths, {max_updates*worst_update:.1f}s trajectory cost")
    print(f"Pilot bound {max_paths} paths and {max_updates*worst_update:.2f} projected trajectory seconds",flush=True)
    choices,probes,profiles=[],[],[]
    for name,d,beta,B,N,init in CASES:
        if perf_counter()-start>plan["time_cap_seconds"]:
            raise RuntimeError("Pilot elapsed-time cap reached before next condition")
        settings=model(d,beta,init)
        ts=tuner_spec(settings,N,B)
        directory=bundles/("tune_"+name)
        result=run_tuner(ts,directory)
        choice=result["best_lr"]
        if choice is None:
            raise RuntimeError(f"Tuner found no evaluable finite rate for {name}; inspect {directory}")
        if name=="anchor":
            constant=32*choice
        cand=pd.read_csv(directory/"candidates.csv")
        cand["case"]=name
        profiles.append(cand)
        records,scale_trials=evaluate_scales(bundles,name,settings,B,N,choice,constant)
        probes.extend(records)
        row=dict(case=name,d=d,beta=beta,batch=B,budget=N,initialization=init,
                 trace=np.sum(np.arange(1.,d+1)**(-beta)),best_lr=choice,
                 risk_status=result["risk_status"],stability_status=result["stability_status"],
                 scale_trials=scale_trials, risk_bracket=json.dumps(result["risk_bracket"]),
                 stability_bracket=json.dumps(result["stability_bracket"]))
        choices.append(row)
        print(f"{name}: eta={choice:g}, {row['risk_status']}, {row['stability_status']}",flush=True)
    choices,probes,profiles=pd.DataFrame(choices),pd.DataFrame(probes),pd.concat(profiles,ignore_index=True)
    choices.to_csv(out/"tuner_results.csv",index=False)
    probes.to_csv(out/"scale_results.csv",index=False)
    profiles.to_csv(out/"all_candidates.csv",index=False)
    save_figures(out,choices,profiles,probes)
    trials=0
    statuses={}
    for runfile in bundles.rglob("runs.csv"):
        counts=pd.read_csv(runfile).status.value_counts()
        for status,count in counts.items():
            statuses[status]=statuses.get(status,0)+int(count)
        trials+=int(counts.sum())
    assert trials<=max_paths
    stats=dict(elapsed_driver_seconds=perf_counter()-start,trajectory_count=trials,
               status_counts_over_grid=statuses,upper_bound_trajectories=max_paths,
               upper_bound_updates=max_updates,projected_loop_seconds=max_updates*worst_update,
               calibration_constant=constant)
    (out/"pilot.json").write_text(json.dumps(stats,indent=2)+"\n")
    if archive:
        with ZipFile(out/"bundles.zip","x",compression=ZIP_DEFLATED) as zf:
            for f in sorted(bundles.rglob("*")):
                if f.is_file():
                    zf.write(f,f.relative_to(out))
        with ZipFile(out/"bundles.zip") as zf:
            assert zf.testzip() is None
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--archive",action="store_true",help="Also create a zip of all replayable experiment bundles")
    args=parser.parse_args()
    print(run(args.output,args.archive))
