"""Regenerate benchmark tables and scientific figures from measured JSONL files."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def read(root,name):
    return pd.DataFrame([json.loads(s) for s in (root/(name+'.jsonl')).read_text().splitlines()])


def aggregate(data,keys,metrics):
    return data.groupby(keys,dropna=False,sort=False)[metrics].agg(['median','min','max']).reset_index()


def flatten(frame):
    frame=frame.copy()
    frame.columns=['_'.join(str(v) for v in key if v) if isinstance(key,tuple) else key for key in frame.columns]
    return frame


def markdown(frame):
    def format_(v):
        if isinstance(v,(float,np.floating)):
            return f'{v:.5g}' if np.isfinite(v) else '—'
        return str(v)
    lines=['| '+' | '.join(frame.columns)+' |','|'+'|'.join(['---']*len(frame.columns))+'|']
    lines += ['| '+' | '.join(format_(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def figure():
    fig=Figure(figsize=(11,7),layout='constrained'); FigureCanvasAgg(fig); return fig


def save(fig,folder,name):
    for ext in ('png','pdf'):
        fig.savefig(folder/(name+'.'+ext),dpi=180)
    fig.clear()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('results/performance/numerics'))
    args=parser.parse_args(); root=args.input
    tables=root/'tables'; plots=root/'figures'
    tables.mkdir(exist_ok=True); plots.mkdir(exist_ok=True)
    scaling=pd.concat([read(root,'scaling'),read(root,'streaming'),read(root,'teacher')],ignore_index=True)
    repetitions=scaling.groupby(['regime','d','rs','variant']).size()
    repeat_note=(str(int(repetitions.iloc[0])) if repetitions.nunique()==1
                 else f'{repetitions.min()}–{repetitions.max()}')
    metrics=['runtime_seconds','setup_seconds','rhs_seconds','risk_seconds','integration_seconds',
             'peak_mib','saved_state_mib','nfev','accepted_steps','risk_max_abs_error',
             'risk_max_relative_error','bias_max_abs_error']
    scale=flatten(aggregate(scaling,['regime','d','rs','variant'],metrics))
    scale.to_csv(tables/'scaling.csv',index=False)
    original=scaling[scaling.variant=='original'].set_index(['d','rs','repeat'])
    comparisons=[]
    for row in scaling.itertuples():
        if row.variant=='original' or row.method!='RK45': continue
        old=original.loc[(row.d,row.rs,row.repeat)]
        comparisons.append(dict(d=row.d,rs=row.rs,variant=row.variant,repeat=row.repeat,
                                risk_difference=float(np.max(np.abs(np.array(row.risks)-old.risks))),
                                bias_difference=float(np.max(np.abs(np.array(row.mismatch)-old.mismatch))),
                                nfev_difference=int(row.nfev-old.nfev),
                                accepted_steps_difference=int(row.accepted_steps-old.accepted_steps)))
    agreement=pd.DataFrame(comparisons)
    agreement.to_csv(tables/'agreement_with_phase1.csv',index=False)
    controls=read(root,'controls').fillna({'rtol':1e-8,'atol':1e-10,'max_step':np.inf})
    control=flatten(aggregate(controls,['method','rtol','atol','max_step','points'],
                              [m for m in metrics if m in controls]))
    control.to_csv(tables/'controls.csv',index=False)
    memory=flatten(aggregate(read(root,'memory'),['points','variant'],metrics))
    memory.to_csv(tables/'memory.csv',index=False)
    stiff=flatten(aggregate(read(root,'stiffness'),['delta','method'],
                            ['runtime_seconds','peak_mib','nfev','njev','nlu','risk_max_abs_error','bias_max_abs_error']))
    stiff.to_csv(tables/'stiffness.csv',index=False)
    risk=flatten(aggregate(read(root,'risk'),['state','d','rs','evaluator'],
                           ['runtime_seconds','peak_mib','risk_abs_error','bias_abs_error']))
    risk.to_csv(tables/'risk.csv',index=False)
    pipeline=flatten(aggregate(read(root,'pipeline'),['d','rs','workers'],
                              ['simulation_seconds','sum_trajectory_seconds','processing_seconds','csv_seconds',
                               'plotting_seconds','parent_peak_mib','worker_peak_sum_mib','worker_peak_max_mib']))
    pipeline.to_csv(tables/'pipeline.csv',index=False)
    variants={'original':('Original RK45','#555555','o'),'auto_RK45':('Guarded RK45','#0072B2','o'),
              'auto_DOP853':('Guarded DOP853','#D89000','^'),
              'stream_RK45':('Stream RK45','#009E73','s'),'stream_DOP853':('Stream DOP853','#A050A0','d')}
    fig=figure(); axs=fig.subplots(2,2)
    for col,regime in enumerate(('fixed','proportional')):
        for variant,(label,color,marker) in variants.items():
            g=scale[(scale.regime==regime)&(scale.variant==variant)].sort_values('d')
            for ax,metric in zip(axs[:,col],['runtime_seconds','peak_mib']):
                ax.plot(g.d,g[metric+'_median'],label=label,color=color,marker=marker,markersize=4)
                ax.fill_between(g.d,g[metric+'_min'],g[metric+'_max'],alpha=.1,color=color)
                ax.set_xscale('log',base=2); ax.set_xticks([256,512,1024,2048],[256,512,1024,2048])
                ax.grid(alpha=.2)
        axs[0,col].set_title('Fixed width: rs=32' if regime=='fixed' else 'Proportional width: rs=d/4')
        axs[0,col].set_yscale('log'); axs[0,col].set_ylabel('Simulation time (s)')
        axs[1,col].set_ylabel('Process peak RSS (MiB)'); axs[1,col].set_xlabel('Ambient dimension d')
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=9)
    fig.suptitle('End-to-end scaling · T=2 · 21 outputs · rtol=1e-8 / atol=1e-10\n'
                 f'Medians and min–max ranges of {repeat_note} fresh processes; one BLAS thread',fontsize=12)
    save(fig,plots,'scaling')
    fig=figure(); axes=fig.subplots(1,2)
    subset=control[(control.points==101)&np.isinf(control.max_step)]
    for method,color,marker in [('RK45','#0072B2','o'),('DOP853','#D89000','^')]:
        g=subset[subset.method==method].sort_values('rtol')
        for ax,metric,label in zip(axes,['risk_max_abs_error','bias_max_abs_error'],['risk','bias mismatch']):
            ax.plot(g[metric+'_median'],g.runtime_seconds_median,marker=marker,color=color,label=method)
            for _,row in g.iterrows():
                ax.annotate(f"rtol={row.rtol:.0e}",(row[metric+'_median'],row.runtime_seconds_median),
                            xytext=(5,5),textcoords='offset points',fontsize=8)
            ax.set(xscale='log',yscale='log',xlabel=f'Maximum absolute {label} error',ylabel='Simulation time (s)')
            ax.grid(alpha=.2); ax.legend()
    fig.suptitle('Runtime versus validated reference error\nd=256, rs=32, T=10, 101 outputs; atol=rtol/100',fontsize=12)
    save(fig,plots,'runtime_accuracy')
    fig=figure(); axes=fig.subplots(1,2)
    for index,variant in enumerate(('original','auto','stream')):
        g=memory[memory.variant==variant].sort_values('points')
        x=np.arange(len(g))+(index-1)*.24
        for ax,metric,label in zip(axes,['peak_mib','runtime_seconds'],['Peak RSS (MiB)','Simulation time (s)']):
            median=g[metric+'_median'].to_numpy()
            err=np.array([median-g[metric+'_min'],g[metric+'_max']-median])
            ax.bar(x,median,width=.23,label={'original':'Original','auto':'Guarded, retained','stream':'Guarded, streaming'}[variant],yerr=err,capsize=2)
            ax.set_xticks([0,1],['21 outputs','501 outputs']); ax.set_ylabel(label); ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=9)
    fig.suptitle('Output storage cost · d=512, rs=128, T=2, RK45\nAll runs: 59 accepted steps, 362 RHS evaluations; same integration tolerances',fontsize=12)
    save(fig,plots,'output_storage')
    sections=['# Measured benchmark tables',f'All values below are medians of {repeat_note} fresh-process measurements. '
              'CSV tables also retain minima and maxima. Times are seconds; memory is process peak MiB. '
              'See docs/PERFORMANCE.md in the source repository for protocol, reference validation and limitations.']
    for heading,frame,columns in [
        ('Scaling',scale,['regime','d','rs','variant','runtime_seconds_median','risk_seconds_median','peak_mib_median','nfev_median','accepted_steps_median','risk_max_abs_error_median','bias_max_abs_error_median']),
        ('Tolerance, step and output-grid controls',control,['method','rtol','max_step','points','runtime_seconds_median','nfev_median','accepted_steps_median','risk_max_abs_error_median','bias_max_abs_error_median']),
        ('Output storage',memory,['points','variant','runtime_seconds_median','peak_mib_median','risk_max_abs_error_median','bias_max_abs_error_median']),
        ('Small-system stiffness',stiff,list(stiff.columns[~stiff.columns.str.endswith(('_min','_max'))])),
        ('Risk evaluation',risk,['state','d','rs','evaluator','runtime_seconds_median','peak_mib_median','risk_abs_error_median']),
        ('Existing parallel pool and processing',pipeline,['d','rs','workers','simulation_seconds_median','processing_seconds_median','csv_seconds_median','plotting_seconds_median','parent_peak_mib_median','worker_peak_sum_mib_median'])]:
        sections += ['## '+heading,markdown(frame[columns])]
    sections += ['For serial runs the worker is the parent; do not add their memory columns. '
                 'For parallel runs the sum of process high-water marks bounds aggregate use but is not a measured simultaneous peak.',
                 'Maximum absolute difference from archived Phase 1 RK45 for all RK45 optimization variants: '
                 f"risk {agreement.risk_difference.max():.3g}, bias {agreement.bias_difference.max():.3g}. "
                 f"Maximum differences in nfev / accepted steps: {agreement.nfev_difference.abs().max()} / {agreement.accepted_steps_difference.abs().max()}."]
    report_path = tables / 'benchmark_tables.md'
    report_path.write_text('\n\n'.join(sections)+'\n')
    print(f'Saved {tables}, {plots}, and {report_path}')


if __name__=='__main__':
    main()
