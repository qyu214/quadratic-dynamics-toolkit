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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker')
    parser.add_argument('--group', choices=['baseline'], default='baseline')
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
    for d in args.dimensions:
        for regime, rs in [('fixed',32), ('proportional',d//4)]:
            for rep in range(args.repeats):
                case = dict(group=args.group, regime=regime, d=d, rs=rs, repeat=rep, points=21, time_max=2.)
                proc = subprocess.run([sys.executable,'-m','scripts.benchmark_numerics','--worker',json.dumps(case)],
                                      env={**os.environ, **THREADS}, capture_output=True, text=True, timeout=180)
                if proc.returncode:
                    raise RuntimeError(proc.stderr)
                result = json.loads(proc.stdout)
                with output.open('a') as f:
                    f.write(json.dumps(result)+'\n')
                print(f"{args.group} d={d} rs={rs} rep={rep}: {result['runtime_seconds']:.3f}s, "
                      f"{result['peak_mib']:.1f} MiB, nfev={result['nfev']}", flush=True)

if __name__ == '__main__':
    main()
