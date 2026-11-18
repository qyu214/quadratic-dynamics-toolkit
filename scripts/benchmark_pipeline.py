"""Time the existing spawn pool, summaries, CSV writing and plotting separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from scripts.benchmark_numerics import THREADS, peak_mib


def measured_job(job):
    from src.experiments import _run_replicate
    rows,diag=_run_replicate(job)
    return rows,diag,os.getpid(),peak_mib()


def worker(case):
    import pandas as pd
    from src.experiment_config import ExperimentConfig
    from src.comparison import summarize_results,plot_comparison
    spec=ExperimentConfig.from_dict({'study_id':'pipeline','base':{
        'd':case['d'],'rs':case['rs'],'time_max':2.,'n_time_points':101,'replicates':4}})
    jobs=[(spec.study_id,spec.conditions[0],i) for i in range(4)]
    start=time.perf_counter()
    if case['workers']==1:
        batches=[measured_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=case['workers'],mp_context=mp.get_context('spawn')) as pool:
            batches=list(pool.map(measured_job,jobs))
    simulation=time.perf_counter()-start
    start=time.perf_counter()
    raw=pd.DataFrame.from_records([row for batch,_,_,_ in batches for row in batch])
    summary,endpoints=summarize_results(raw)
    processing=time.perf_counter()-start
    with tempfile.TemporaryDirectory(prefix='quadratic-benchmark-') as output:
        output=Path(output)
        start=time.perf_counter()
        for name,frame in [('trajectories',raw),('summary',summary),('endpoints',endpoints)]:
            frame.to_csv(output/(name+'.csv'),index=False)
        csv_seconds=time.perf_counter()-start
        start=time.perf_counter(); plot_comparison(summary,output/'figures')
        plotting=time.perf_counter()-start
    workers={}
    for _,_,pid,peak in batches:
        workers[pid]=max(workers.get(pid,0),peak)
    return {**case,'simulation_seconds':simulation,'processing_seconds':processing,
            'csv_seconds':csv_seconds,'plotting_seconds':plotting,
            'sum_trajectory_seconds':sum(diag['runtime_seconds'] for _,diag,_,_ in batches),
            'parent_peak_mib':peak_mib(),'worker_peak_sum_mib':sum(workers.values()),
            'worker_peak_max_mib':max(workers.values()),'processes_used':len(workers),
            'memory_note':'sum of process high-water marks is an upper bound, not simultaneous peak RSS'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker'); parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--output',default='results/performance/numerics/pipeline.jsonl')
    args=parser.parse_args()
    if args.repeats < 1: parser.error('repeats must be positive')
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker)))); return
    path=Path(args.output)
    if path.exists(): parser.error('Choose a fresh output path')
    path.parent.mkdir(parents=True,exist_ok=True)
    for d,rs in [(32,8),(512,128),(1024,256)]:
        for workers in (1,2,4):
            for rep in range(args.repeats):
                case=dict(d=d,rs=rs,workers=workers,repeat=rep)
                proc=subprocess.run([sys.executable,'-m','scripts.benchmark_pipeline','--worker',json.dumps(case)],
                                    env={**os.environ,**THREADS},capture_output=True,text=True,timeout=300)
                if proc.returncode: raise RuntimeError(proc.stderr)
                result=json.loads(proc.stdout)
                with path.open('a') as f: f.write(json.dumps(result)+'\n')
                print(f"d={d} rs={rs} workers={workers}: simulate={result['simulation_seconds']:.3f}s "
                      f"plot={result['plotting_seconds']:.3f}s",flush=True)


if __name__=='__main__':
    main()
