"""Isolated, single-BLAS-thread numerical benchmarks. See docs/PERFORMANCE.md."""
import argparse
import hashlib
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
    if case['group'] == 'reference':
        return reference_worker(case)
    if case.get('variant','original') != 'original':
        return optimized_worker(case)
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
        W, b, lam, B, times, rtol=case.get('rtol', 1e-8), atol=case.get('atol', 1e-10),
        delta=case.get('delta',.05), max_step=case.get('max_step',np.inf))
    elapsed = time.perf_counter()-start
    return {**case, **stats, 'runtime_seconds': elapsed, 'setup_seconds': setup,
            'peak_mib': peak_mib(), 'teacher_mib': B.nbytes/1024**2,
            'risk_final': float(risks[-1]), 'bias_final': float(mismatch[-1]),
            'risks':risks.tolist(), 'mismatch':mismatch.tolist(),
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


def setup(case):
    import numpy as np
    from src.dgps import make_diagonal_spectrum, initialize_student, initialize_bias
    d,rs=case['d'],case['rs']
    rng=np.random.default_rng(np.random.SeedSequence([20261019,d,rs,0]))
    W=initialize_student(rng,d,rs); b=initialize_bias(rng)
    lam,B=make_diagonal_spectrum(d,.35,.35,case.get('r',d))
    times=np.r_[0.,np.geomspace(.02,case.get('time_max',2.),case.get('points',21)-1)]
    return W,b,lam,B,times


def optimized_worker(case):
    import numpy as np
    import scipy
    from src.methods_optimized import solve_paper_population_gf_optimized as solve
    start=time.perf_counter(); args=setup(case)
    if case.get('teacher_storage')=='dense':
        args=(*args[:3],np.diag(args[3]),args[4])
    setup_seconds=time.perf_counter()-start
    options=dict(method=case.get('method','RK45'),rtol=case.get('rtol',1e-8),
                 atol=case.get('atol',1e-10),delta=case.get('delta',.05),
                 max_step=case.get('max_step',np.inf),return_diagnostics=True)
    if 'state_storage' in case:
        options['state_storage']=case['state_storage']
    _,risks,mismatch,stats=solve(*args,**options)
    return {**case,**stats,'setup_seconds':setup_seconds,'peak_mib':peak_mib(),
            'saved_state_mib':stats['retained_state_bytes']/1024**2,
            'teacher_mib':args[3].nbytes/1024**2,
            'risks':risks.tolist(),'mismatch':mismatch.tolist(),
            'risk_final':float(risks[-1]),'bias_final':float(mismatch[-1]),
            'numpy':np.__version__,'scipy':scipy.__version__,'python':platform.python_version()}


def reference_worker(case):
    import numpy as np
    from src.methods_optimized import solve_paper_population_gf_optimized as solve
    args=setup(case)
    common=dict(delta=case.get('delta',.05),risk_evaluator='dense',return_diagnostics=True)
    primary=solve(*args,method='DOP853',rtol=2e-13,atol=2e-15,**common)
    cross=solve(*args,method='RK45',rtol=1e-12,atol=1e-14,**common)
    coarse=solve(*args,method='DOP853',rtol=1e-12,atol=1e-14,**common)
    errors={}
    for name,other in [('cross_method',cross),('tightening',coarse)]:
        errors[name+'_risk_max_abs']=float(np.max(np.abs(primary[1]-other[1])))
        errors[name+'_bias_max_abs']=float(np.max(np.abs(primary[2]-other[2])))
    # A failing reference stops benchmarking instead of treating it as truth.
    if max(errors.values()) > 1e-8:
        raise RuntimeError(f'Reference did not validate: {errors}')
    np.savez(case['reference_path'],times=primary[0],risks=primary[1],mismatch=primary[2])
    return {**case,**errors,'primary_nfev':primary[3]['nfev'],'cross_nfev':cross[3]['nfev'],
            'primary_seconds':primary[3]['runtime_seconds']}


def reference_name(case):
    values={k:case.get(k,default) for k,default in
            [('d',None),('rs',None),('r',case['d']),('delta',.05),('time_max',2.),('points',21)]}
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()[:16]+'.npz'


def run_worker(case):
    proc=subprocess.run([sys.executable,'-m','scripts.benchmark_numerics','--worker',json.dumps(case)],
                        env={**os.environ,**THREADS},capture_output=True,text=True,timeout=300)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)


def make_cases(args):
    cases=[]
    for d in args.dimensions:
        for regime,rs in [('fixed',32),('proportional',d//4)]:
            for rep in range(args.repeats):
                case=dict(group=args.group,regime=regime,d=d,rs=rs,repeat=rep,points=21,time_max=2.)
                if args.group=='risk':
                    cases.extend({**case,'evaluator':method,'state':state}
                                 for state in ('initial','near_fit') for method in ('dense','auto','blocked'))
                elif args.group=='scaling':
                    cases.append({**case,'variant':'original','method':'RK45'})
                    cases.extend({**case,'variant':'auto_'+method,'method':method}
                                 for method in ('RK45','DOP853'))
                elif args.group=='streaming':
                    cases.extend({**case,'variant':'stream_'+method,'method':method,'state_storage':'stream'}
                                 for method in ('RK45','DOP853'))
                elif args.group=='teacher':
                    cases.append({**case,'variant':'auto_dense_teacher','method':'RK45','teacher_storage':'dense'})
                elif args.group=='baseline':
                    cases.append(case)
    if args.group in ('controls','memory','stiffness'):
        cases=[]
        for rep in range(args.repeats):
            base=dict(group=args.group,d=256,rs=32,repeat=rep,points=101,time_max=10.,variant='auto')
            if args.group=='controls':
                for method in ('RK45','DOP853'):
                    for rtol in (1e-6,1e-8,1e-10):
                        cases.append({**base,'method':method,'rtol':rtol,'atol':rtol/100})
                    for max_step in (.05,.2):
                        cases.append({**base,'method':method,'max_step':max_step})
                    for points in (21,501):
                        cases.append({**base,'method':method,'points':points})
            elif args.group=='memory':
                for points in (21,501):
                    for variant in ('original','auto','stream'):
                        cases.append({**base,'d':512,'rs':128,'time_max':2.,'points':points,
                                      'variant':variant,'state_storage':'stream' if variant=='stream' else 'retained'})
            else:
                for delta in (.05,.005,.0005):
                    for method in ('RK45','DOP853','LSODA'):
                        cases.append({**base,'d':16,'rs':4,'time_max':2.,'delta':delta,'method':method})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker')
    parser.add_argument('--group', choices=['baseline','risk','scaling','controls','memory','stiffness','streaming','teacher'], default='baseline')
    parser.add_argument('--dimensions', type=int, nargs='+', default=[256,512])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', default='results/performance/numerics/baseline.jsonl')
    args = parser.parse_args()
    if args.repeats < 1 or any(d < 4 for d in args.dimensions):
        parser.error('repeats must be positive and dimensions must be >= 4')
    if args.worker:
        case=json.loads(args.worker)
        result=worker(case)
        if case.get('reference_path') and case['group']!='reference':
            import numpy as np
            with np.load(case['reference_path']) as ref:
                for field,key in [('risk','risks'),('bias','mismatch')]:
                    error=np.abs(np.array(result[key])-ref[key])
                    result[field+'_max_abs_error']=float(np.max(error))
                    result[field+'_final_abs_error']=float(error[-1])
                result['risk_max_relative_error']=float(np.max(np.abs(np.array(result['risks'])-ref['risks'])/np.maximum(np.abs(ref['risks']),1e-30)))
        print(json.dumps(result, allow_nan=False))
        return
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error(f'Output exists: {output}; choose a new path')
    cases=make_cases(args)
    for case in cases:
        if args.group not in ('baseline','risk'):
            ref_dir=output.parent/'references'; ref_dir.mkdir(exist_ok=True)
            case['reference_path']=str(ref_dir/reference_name(case))
            if not Path(case['reference_path']).exists():
                print(f"Validating reference d={case['d']} rs={case['rs']} T={case['time_max']} points={case['points']}",flush=True)
                validation=run_worker({**case,'group':'reference'})
                with (ref_dir/'validation.jsonl').open('a') as f:
                    f.write(json.dumps(validation)+'\n')
        result=run_worker(case)
        with output.open('a') as f:
            f.write(json.dumps(result)+'\n')
        print(f"{args.group} {case.get('variant','')} {case.get('method','')} d={case['d']} rs={case['rs']} rep={case['repeat']}: "
              f"{result['runtime_seconds']:.3f}s, {result['peak_mib']:.1f} MiB, nfev={result['nfev']}",flush=True)

if __name__ == '__main__':
    main()
