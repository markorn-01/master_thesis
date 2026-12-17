"""Review compact periodic turbulence histories without rerunning hydro.

Flow Mach is a volume-weighted RMS gas statistic. Shock Mach/density jumps
describe detected surface samples with equal count weights, not gas volume or
surface area. No grouping, energy integration or stationarity test is added.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_table(path):
    with path.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'Empty history: {path}')
    return {key:np.asarray([float(row[key]) for row in rows]) for key in rows[0]}


def load_evolution(root):
    """Check timing, gas health and histogram accounting before plotting."""
    root=Path(root)
    metadata=json.loads((root/'metadata.json').read_text())
    if (metadata.get('status')!='complete' or not metadata.get('periodic_analysis')
            or metadata.get('mhd') or metadata.get('winds')):
        raise ValueError('Supply a completed source-free periodic-analysis hydro run.')
    flow=read_table(root/'online/flow_history.csv')
    shocks=read_table(root/'online/history.csv')
    time=flow['time']
    if (not np.isfinite(time).all() or len(time)<3 or np.any(np.diff(time)<=0)
            or not np.array_equal(time,shocks['time'])):
        raise ValueError('Flow and shock histories must share strictly increasing finite event times.')
    for key in ('requested_times','actual_times'):
        expected=np.asarray(metadata[key])
        if expected.shape!=time.shape or not np.allclose(time,expected,rtol=0,atol=1e-6):
            raise ValueError(f'History events do not match {key}.')
    if (not all(np.isfinite(v).all() for v in flow.values())
            or any(np.any(flow[key]<=0) for key in ('mass','density_min','density_max','pressure_min','pressure_max','internal_energy'))
            or any(np.any(flow[key]<0) for key in ('kinetic_energy','velocity_rms','rms_local_mach'))
            or np.any(flow['density_min']>flow['density_max']) or np.any(flow['pressure_min']>flow['pressure_max'])):
        raise ValueError('Flow histories contain invalid or nonpositive gas measurements.')
    selected=shocks['surface_cells_outside_injection']
    if not np.array_equal(selected,shocks['surface_cells_all']):
        raise ValueError('Source-free histories must retain every detected surface sample.')
    count_keys=['surface_cells_all','surface_cells_outside_injection','sample_positions_unknown']
    for prefix in ('mach','density_jump'):
        count_keys.extend(prefix+'_'+suffix for suffix in ('valid_count','invalid_count','underflow','overflow'))
    for key in count_keys:
        values=shocks[key]
        if not np.isfinite(values).all() or (values<0).any() or np.any(values!=np.floor(values)):
            raise ValueError(f'Invalid integer sample accounting: {key}')
    if np.any(shocks['sample_positions_unknown']>selected):
        raise ValueError('Unknown endpoints exceed selected samples.')
    for prefix in ('mach','density_jump'):
        valid=shocks[prefix+'_valid_count']
        if not np.array_equal(valid+shocks[prefix+'_invalid_count'],selected):
            raise ValueError(f'Valid and invalid {prefix} samples do not account for the selected population.')
        q=np.stack([shocks[prefix+'_'+key] for key in ('p16','median','p84')],axis=1)
        if (not np.isnan(q[valid==0]).all() or not np.isfinite(q[valid>0]).all()
                or np.any(q[valid>0]<=0) or np.any(np.diff(q[valid>0],axis=1)<0)):
            raise ValueError(f'Invalid or misleading missing {prefix} percentiles.')
    histogram_paths=sorted((root/'online').glob('histograms_*.npz'))
    expected_paths=[root/'online'/f'histograms_{i:04d}.npz' for i in range(len(time))]
    if histogram_paths!=expected_paths:
        raise ValueError('Histogram event files do not match the history.')
    reference_edges={}
    for i,path in enumerate(histogram_paths):
        with np.load(path,allow_pickle=False) as archive:
            if not np.isclose(float(archive['time']),time[i],rtol=0,atol=1e-6):
                raise ValueError('Histogram time does not match the history.')
            for prefix in ('mach','density_jump'):
                counts,edges=archive[prefix+'_counts'],archive[prefix+'_edges']
                if (counts.ndim!=1 or edges.shape!=(counts.size+1,) or not np.isfinite(edges).all()
                        or np.any(np.diff(edges)<=0) or counts.dtype.kind not in 'iu' or (counts<0).any()):
                    raise ValueError('Invalid histogram bins or counts.')
                if i==0:reference_edges[prefix]=edges.copy()
                if not np.array_equal(edges,reference_edges[prefix]):
                    raise ValueError('Histogram edges changed between events.')
                accounted=counts.sum()+shocks[prefix+'_underflow'][i]+shocks[prefix+'_overflow'][i]
                if accounted!=shocks[prefix+'_valid_count'][i]:
                    raise ValueError(f'Histogram does not account for valid {prefix} samples at event {i}.')
    mass_error=float(np.max(np.abs(flow['mass']/flow['mass'][0]-1)))
    if mass_error>1e-5:
        raise ValueError('Recorded mass drift exceeds the pilot flow-health tolerance.')
    turnover=metadata.get('turnover_time')
    if turnover is not None and (not np.isfinite(turnover) or turnover<=0):
        raise ValueError('Invalid recorded nominal driving time.')
    final={key:float(flow[key][-1]) for key in ('kinetic_energy','internal_energy','velocity_rms','rms_local_mach')}
    final.update(surface_samples=int(selected[-1]),mach_valid_samples=int(shocks['mach_valid_count'][-1]),
                 density_jump_valid_samples=int(shocks['density_jump_valid_count'][-1]))
    for prefix in ('mach','density_jump'):
        value=shocks[prefix+'_median'][-1]
        final[prefix+'_median']=float(value) if np.isfinite(value) else None
    summary=dict(review_passed=True,events=len(time),time_start=float(time[0]),time_end=float(time[-1]),
        num_cells=metadata['num_cells'],backend=metadata['backend'],mass_max_relative_error=mass_error,
        nominal_driving_time=turnover,
        nominal_driving_times_elapsed=None if turnover is None else float((time[-1]-time[0])/turnover),
        internal_energy_change=float(flow['internal_energy'][-1]-flow['internal_energy'][0]),
        peak_surface_samples=int(selected.max()),final=final,
        histogram_accounting_passed=True,finite_positive_flow=True,
        gas_mach_definition='sqrt(volume mean(v^2 rho / (gamma P)))',
        shock_summary_weighting='one count per finite positive detected surface sample; not area weighted',
        stationarity_assessed=False,
        scope='Saved histories and histogram accounting only; no new hydro, shock completeness, periodic grouping, stationarity or energy-budget validation.')
    paths=[root/'metadata.json',root/'online/flow_history.csv',root/'online/history.csv',*histogram_paths]
    summary['input_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    summary['review_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return flow,shocks,summary


def render_overview(flow,shocks,summary,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True)
    time=flow['time']
    ax=axes[0,0]
    ax.plot(time,flow['kinetic_energy'],label='Kinetic')
    ax.plot(time,flow['internal_energy'],label='Internal')
    ax.set(title='Gas energies (whole box)',ylabel='Energy (code units)');ax.legend()
    ax=axes[0,1]
    ax.plot(time,flow['rms_local_mach'],color='tab:blue')
    ax.set(title='Gas RMS local Mach',ylabel='Volume-weighted RMS Mach')
    ax=axes[0,2]
    ax.plot(time,flow['density_min'],label='Minimum')
    ax.plot(time,flow['density_max'],label='Maximum')
    ax.set(title='Gas density range',ylabel='Density (code units)');ax.legend()
    ax=axes[1,0]
    ax.plot(time,shocks['surface_cells_all'],label='All detected')
    ax.plot(time,shocks['mach_valid_count'],'--',label='Valid Mach')
    ax.plot(time,shocks['density_jump_valid_count'],':',label='Valid density ratio')
    ax.set(title='Detected surface samples',ylabel='Number of cell samples');ax.legend()
    for ax,prefix,title,ylabel in ((axes[1,1],'mach','Shock Mach distribution','Shock Mach'),
                                   (axes[1,2],'density_jump','Sampled density-ratio distribution','Downstream / upstream density')):
        ax.fill_between(time,shocks[prefix+'_p16'],shocks[prefix+'_p84'],alpha=.2,label='16th–84th percentiles')
        ax.plot(time,shocks[prefix+'_median'],label='Median')
        ax.set(title=title,ylabel=ylabel);ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=.22);ax.set_xlabel('Actual simulation time (code units)')
    turnover=summary['nominal_driving_time']
    duration='' if turnover is None else f" | {summary['nominal_driving_times_elapsed']:.2f} nominal driving times"
    fig.suptitle(f"Periodic hydro turbulence | {summary['num_cells']}³ | {summary['events']} saved events"+duration,fontsize=15)
    fig.text(.5,.015,'Shock summaries count detected samples; they are not area weighted. Gaps mean no valid measurement.\n'
             'Gas internal energy includes compression and heating; it is not the shock-flux integral. Stationarity is not established.',
             ha='center',fontsize=9,color='#455260')
    fig.tight_layout(rect=(0,.07,1,.95));fig.savefig(path,dpi=160);plt.close(fig)


def run(args):
    flow,shocks,summary=load_evolution(args.run_dir)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    render_overview(flow,shocks,summary,args.output_dir/'evolution_overview.png')
    (args.output_dir/'evolution_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in summary.items() if key not in ('input_sha256','review_source_sha256')},indent=2))
    print('Figure:',args.output_dir/'evolution_overview.png')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args())
