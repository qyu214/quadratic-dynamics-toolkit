"""Isolated, single-BLAS-thread numerical benchmarks. See docs/PERFORMANCE.md."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

THREADS = {k: '1' for k in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                            'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}


def peak_mib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == 'darwin' else 1024)


def worker(case):
    import numpy as np
    import scipy
    from scipy.integrate import RK45, solve_ivp
    from src.dgps import make_diagonal_model, initialize_student, initialize_bias
    from scripts import _phase1_reference as baseline
    if case['group'] == 'risk':
        return risk_worker(case)
    d, rs = case['d'], case['rs']
    rng = np.random.default_rng(np.random.SeedSequence([20261019, d, rs, 0]))
    start = time.perf_counter()
    W = initialize_student(rng, d, rs)
    b = initialize_bias(rng)
    lam, B = make_diagonal_model(d, .35, .35, case.get('r', d))
    setup = time.perf_counter() - start
    times = np.r_[0., np.geomspace(.02, case.get('time_max', 2.), case.get('points', 21)-1)]
    stats = dict(rhs_seconds=0., risk_seconds=0., accepted_steps=0)
    class CountedRK45(RK45):
        def step(self):
            message = super().step()
            if self.status != 'failed':
                stats['accepted_steps'] += 1
            return message
    def measured_solve(*args, **kwargs):
        kwargs['method'] = CountedRK45
        start = time.perf_counter()
        result = solve_ivp(*args, **kwargs)
        stats.update(integration_seconds=time.perf_counter()-start, nfev=result.nfev,
                     njev=result.njev, nlu=result.nlu, saved_state_mib=result.y.nbytes/1024**2)
        return result
    original_field, original_risk = baseline.low_rank_field, baseline.population_risk_and_gradients
    def field(*args):
        start = time.perf_counter()
        result = original_field(*args)
        stats['rhs_seconds'] += time.perf_counter()-start
        return result
    def risk(*args):
        start = time.perf_counter()
        result = original_risk(*args)
        stats['risk_seconds'] += time.perf_counter()-start
        return result
    baseline.solve_ivp, baseline.low_rank_field, baseline.population_risk_and_gradients = measured_solve, field, risk
    start = time.perf_counter()
    _, risks, mismatch = baseline.solve_paper_population_gf_optimized(
        W, b, lam, B, times, rtol=case.get('rtol', 1e-8), atol=case.get('atol', 1e-10))
    elapsed = time.perf_counter()-start
    return {**case, **stats, 'runtime_seconds': elapsed, 'setup_seconds': setup,
            'peak_mib': peak_mib(), 'teacher_mib': B.nbytes/1024**2,
            'risk_final': float(risks[-1]), 'bias_final': float(mismatch[-1]),
            'numpy': np.__version__, 'scipy': scipy.__version__, 'python': platform.python_version()}


def risk_worker(case):
    import numpy as np
    from src.dgps import make_diagonal_spectrum, initialize_student
    from src.methods import population_risk_and_gradients
    from src.risk import population_risk, _trace_terms
    d, rs = case['d'], case['rs']
    r = d if case['state'] == 'initial' else min(d,rs)
    lam, diagonal = make_diagonal_spectrum(d,.35,.35,r)
    rng = np.random.default_rng(np.random.SeedSequence([20261019,d,rs,0]))
    W = initialize_student(rng,d,rs)
    b = .3
    if case['state'] == 'near_fit':
        W[:] = 0
        W[np.arange(r),np.arange(r)] = np.sqrt(rs*diagonal[:r])*(1+1e-8)
        b = float(np.sum(lam[:,None]*W*W)/rs)
    teacher = np.diag(diagonal) if case['evaluator']=='dense' else diagonal
    stats={}
    population_risk(W,b,lam,teacher,evaluator=case['evaluator'])  # warm-up
    start=time.perf_counter()
    for _ in range(10):
        actual,e=population_risk(W,b,lam,teacher,evaluator=case['evaluator'],diagnostics=stats)
    elapsed=(time.perf_counter()-start)/10
    peak=peak_mib()  # Reference allocation below must not contaminate the measured peak.
    reference,_,_,ref_e=population_risk_and_gradients(W,b,lam,np.diag(diagonal))
    raw,_,_=_trace_terms(W,lam,diagonal)
    return {**case,**stats,'runtime_seconds':elapsed,'risk_seconds':elapsed,'peak_mib':peak,
            'nfev':0,'risk':actual,'reference_risk':reference,'risk_abs_error':abs(actual-reference),
            'bias_abs_error':abs(e-ref_e),'raw_trace_covariance_risk':raw}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker')
    parser.add_argument('--group', choices=['baseline','risk'], default='baseline')
    parser.add_argument('--dimensions', type=int, nargs='+', default=[256,512])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', default='results/performance/numerics/baseline.jsonl')
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker)), allow_nan=False))
        return
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error(f'Output exists: {output}; choose a new path')
    cases=[]
    for d in args.dimensions:
        for regime, rs in [('fixed',32), ('proportional',d//4)]:
            for rep in range(args.repeats):
                case = dict(group=args.group, regime=regime, d=d, rs=rs, repeat=rep, points=21, time_max=2.)
                if args.group == 'risk':
                    cases.extend({**case,'evaluator':method,'state':state}
                                 for state in ('initial','near_fit') for method in ('dense','auto','blocked'))
                else:
                    cases.append(case)
    for case in cases:
                proc = subprocess.run([sys.executable,'-m','scripts.benchmark_numerics','--worker',json.dumps(case)],
                                      env={**os.environ, **THREADS}, capture_output=True, text=True, timeout=180)
                if proc.returncode:
                    raise RuntimeError(proc.stderr)
                result = json.loads(proc.stdout)
                with output.open('a') as f:
                    f.write(json.dumps(result)+'\n')
                print(f"{args.group} d={case['d']} rs={case['rs']} rep={case['repeat']}: {result['runtime_seconds']:.3f}s, "
                      f"{result['peak_mib']:.1f} MiB, nfev={result['nfev']}", flush=True)

if __name__ == '__main__':
    main()
