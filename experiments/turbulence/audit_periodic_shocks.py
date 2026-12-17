"""Static translation audit of the existing finder on a periodic gas grid.

One RH planar shock plus a broad smooth expansion return makes a consistent
periodic initial field. No hydro evolution is performed. A wrapped halo is an
audit control only, not a change to the production single-state analyzer.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from astronomix import SimulationConfig,construct_primitive_state,finalize_config,get_helper_data,get_registered_variables
from astronomix.option_classes.simulation_config import BoundarySettings,BoundarySettings1D,PERIODIC_BOUNDARY
from experiments.shock.analyze_state import analyze_shock_state_device
from experiments.shock.run_planar_shock_benchmark import rankine_hugoniot_states
from experiments.turbulence.audit_pilot_comparison import array_difference


def periodic_planar_state(n,mach=5.,ramp_cells=0.,axis=0):
    if not isinstance(n,int) or n<16 or n%8 or axis not in (0,1,2):
        raise ValueError('Use a cubic grid of at least 16 cells, multiple of eight, and axis 0, 1 or 2.')
    if not np.isfinite(ramp_cells) or ramp_cells<0 or ramp_cells>n/8:
        raise ValueError('Ramp width must be finite and between zero and N/8 cells.')
    if not np.isfinite(mach) or mach<=1:
        raise ValueError('Mach must be finite and above one.')
    rh=rankine_hugoniot_states(mach)
    side=BoundarySettings1D(PERIODIC_BOUNDARY,PERIODIC_BOUNDARY)
    config=SimulationConfig(dimensionality=3,num_cells=n,box_size=1.,mhd=False,
        donate_state=False,progress_bar=False,print_elapsed_time=False,
        boundary_settings=BoundarySettings(side,side,side))
    registry=get_registered_variables(config)
    x=(np.arange(n)+.5)/n
    def smooth(a):
        a=np.clip(a,0.,1.);return a*a*(3.-2.*a)
    rising=(x>=.5).astype(float) if ramp_cells==0 else smooth((x-.5)/(ramp_cells/n)+.5)
    # The return is expansive: velocity increases, so it is not another shock.
    weight=rising*(1.-smooth((x-.75)/(.9375-.75)))
    shape=[1,1,1];shape[axis]=n
    weight=np.broadcast_to(weight.reshape(shape),(n,n,n)).astype(np.float32)
    rho=1.+weight*(rh['density_ratio']-1.)
    pressure=1.+weight*(rh['pressure_ratio']-1.)
    velocity=-rh['upstream_velocity']+weight*(rh['upstream_velocity']-rh['downstream_velocity'])
    velocities=[np.zeros_like(rho) for _ in range(3)];velocities[axis]=velocity
    state=construct_primitive_state(config=config,registered_variables=registry,
        density=jnp.asarray(rho),velocity_x=jnp.asarray(velocities[0]),
        velocity_y=jnp.asarray(velocities[1]),velocity_z=jnp.asarray(velocities[2]),gas_pressure=jnp.asarray(pressure))
    return state,finalize_config(config,state.shape),registry,rh


def make_evaluator(config,registry,halo=0):
    n=config.num_cells.x
    if halo and (not isinstance(halo,int) or halo<12):
        raise ValueError('This primary-profile halo control requires at least twelve cells.')
    if halo:
        config=finalize_config(config._replace(box_size=float(1.+2.*halo/n)),(5,n+2*halo,n+2*halo,n+2*halo))
    helper=get_helper_data(config)
    def evaluate(state):
        if halo:
            state=jnp.pad(state,((0,0),(halo,halo),(halo,halo),(halo,halo)),mode='wrap')
        result,mach,flux,samples=analyze_shock_state_device(state,config,registry,helper)
        p2,p1,rho2,rho1,valid,post,pre=samples
        fields=dict(surface=result.shock_surface_cells,zone=result.shock_zones,
            normals=result.shock_direction,offset=result.shock_surface_offsets,mach=mach,
            flux=flux,sampling_valid=valid,p2=p2,p1=p1,rho2=rho2,rho1=rho1,
            post_distance=post,pre_distance=pre)
        if halo:
            crop=(slice(halo,halo+n),)*3
            fields={name:value[(slice(None),*crop)] if name=='normals' else value[crop]
                    for name,value in fields.items()}
        return fields
    return jax.jit(evaluate)


def summarize(fields,axis,n,mach,density_ratio,shock_face=None):
    surface=fields['surface'].astype(bool)
    valid=surface & fields['sampling_valid'] & np.isfinite(fields['mach']) & (fields['mach']>0)
    density_valid=valid & np.isfinite(fields['rho1']) & np.isfinite(fields['rho2']) & (fields['rho1']>0) & (fields['rho2']>0)
    columns=np.sum(surface,axis=axis)
    values=fields['mach'][valid]
    ratios=fields['rho2'][density_valid]/fields['rho1'][density_valid]
    position_error=None
    if shock_face is not None and surface.any():
        indices=np.argwhere(surface)[:,axis]
        refined=indices+.5+fields['normals'][axis][surface]*fields['offset'][surface]
        delta=(refined-shock_face+n/2)%n-n/2
        position_error=float(np.max(np.abs(delta)))
    return dict(surface_samples=int(surface.sum()),valid_mach_samples=int(valid.sum()),
        expected_axis_columns=n*n,covered_columns=int(np.count_nonzero(columns)),
        missing_columns=int(np.count_nonzero(columns==0)),multiply_sampled_columns=int(np.count_nonzero(columns>1)),
        mach_median=float(np.median(values)) if values.size else None,
        sampled_density_ratio_median=float(np.median(ratios)) if ratios.size else None,
        maximum_periodic_position_error_cells=position_error,
        all_surface_mach_valid=bool(surface.any() and np.array_equal(valid,surface)),
        all_surface_mach_matches_rh=bool(values.size and np.allclose(values,mach,rtol=1e-6,atol=1e-8)),
        all_surface_density_matches_rh=bool(ratios.size and np.allclose(ratios,density_ratio,rtol=1e-6,atol=1e-8)))


def compare_translation(actual,base,shift):
    rolled={key:np.roll(value,shift,axis=(1,2,3) if key=='normals' else (0,1,2)) for key,value in base.items()}
    surface_equal=np.array_equal(actual['surface'],rolled['surface'])
    common=actual['surface'] & rolled['surface']
    comparisons={key:array_difference(actual[key][common],rolled[key][common])
                 for key in ('mach','flux','p2','p1','rho2','rho1','post_distance','pre_distance','offset')}
    comparisons['normals']=array_difference(np.moveaxis(actual['normals'],0,-1)[common],
                                          np.moveaxis(rolled['normals'],0,-1)[common])
    return dict(surface_mask_exact=bool(surface_equal),
        zone_mask_exact=bool(np.array_equal(actual['zone'],rolled['zone'])),
        surface_mask_mismatched_cells=int(np.count_nonzero(actual['surface']!=rolled['surface'])),
        common_surface_samples=int(common.sum()),
        common_surface_fields_pass=bool(common.any() and all(v['passed'] for v in comparisons.values())),
        surface_fields_pass=bool(surface_equal and common.any() and all(v['passed'] for v in comparisons.values())),
        comparisons=comparisons)


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def make_figure(folder,rows,profiles,n,mach):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    x=profiles['x']
    for key,label in (('density','Density'),('pressure','Pressure'),('temperature','P/rho')):
        axes[0,0].plot(x,profiles[key],label=label)
    axes[0,0].set(title='Periodic RH jump + smooth expansion return',xlabel='x',ylabel='Upstream-normalized value')
    axes[0,0].legend(fontsize=8)
    for ramp in sorted(set(r['ramp_cells'] for r in rows)):
        for mode,color in (('native','tab:orange'),('halo_control','tab:blue')):
            selected=sorted([r for r in rows if r['axis']==0 and r['ramp_cells']==ramp
                             and r['mode']==mode and r['translation']=='normal'],key=lambda r:r['shock_face_cell'])
            positions=[r['shock_face_cell']/n for r in selected]
            style='-' if ramp==0 else '--'
            label=f'{mode}, width {ramp:g}'
            axes[0,1].plot(positions,[r['surface_samples'] for r in selected],style+'o',color=color,label=label)
            axes[1,0].plot(positions,[r['mach_median'] if r['mach_median'] is not None else np.nan for r in selected],style+'o',color=color)
            axes[1,1].plot(positions,[r['covered_columns']/(n*n)*100 for r in selected],style+'o',color=color)
    axes[0,1].axhline(n*n,color='black',linestyle=':',label='One sample per transverse column')
    axes[0,1].set(title='Detected surface samples',ylabel='Sample count')
    axes[0,1].legend(fontsize=7)
    axes[1,0].axhline(mach,color='black',linestyle=':')
    axes[1,0].set(title='Mach of valid surface samples',ylabel='Median Mach')
    axes[1,1].axhline(100,color='black',linestyle=':')
    axes[1,1].set(title='Columns with a detected surface',ylabel='Coverage (%)',ylim=(-3,105))
    for ax in (axes[0,1],axes[1,0],axes[1,1]):
        ax.set_xlabel('Shock plane position in periodic unit box');ax.set_xlim(-.02,1.02)
        ax.grid(alpha=.2)
    fig.suptitle(f'Periodic-boundary audit, {n}³ | existing finder vs wrapped-halo control')
    fig.savefig(folder/'periodic_boundary_audit.png',dpi=180)
    plt.close(fig)


def run(args):
    if not args.resolutions or len(set(args.resolutions))!=len(args.resolutions):
        raise ValueError('Provide distinct resolutions.')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    sources=[Path(__file__),Path('experiments/shock/analyze_state.py'),
        Path('experiments/shock/run_planar_shock_benchmark.py'),Path('astronomix/option_classes/simulation_config.py'),
        *Path('astronomix/_physics_modules/_shock_finder').glob('*.py')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    reports=[]
    for n in args.resolutions:
        folder=args.output_dir/f'n{n:03d}';folder.mkdir()
        all_rows=[];details=[];first_profile=None;evaluators=None
        for width in args.ramp_cells:
            for axis in (0,1,2):
                state,config,registry,rh=periodic_planar_state(n,args.mach,width,axis)
                if evaluators is None:
                    evaluators={'native':make_evaluator(config,registry),
                                'halo_control':make_evaluator(config,registry,args.halo)}
                base={mode:{k:np.asarray(v) for k,v in evaluate(state).items()} for mode,evaluate in evaluators.items()}
                if first_profile is None:
                    first_profile=dict(x=(np.arange(n)+.5)/n,density=np.asarray(state[0,:,0,0]),
                        pressure=np.asarray(state[4,:,0,0]),temperature=np.asarray(state[4,:,0,0]/state[0,:,0,0]))
                shifts=[]
                for face in (0,1,2,n//2,n-2,n-1):
                    shift=[0,0,0];shift[axis]=face-n//2;shifts.append(('normal',tuple(shift),face))
                shift=[0,0,0];shift[(axis+1)%3]=1
                shifts.append(('transverse',tuple(shift),n//2))
                for kind,shift,face in shifts:
                    translated=jnp.roll(state,shift,axis=(1,2,3))
                    for mode,evaluate in evaluators.items():
                        measured={k:np.asarray(v) for k,v in evaluate(translated).items()}
                        summary=summarize(measured,axis,n,args.mach,rh['density_ratio'],shock_face=face)
                        comparison=compare_translation(measured,base[mode],shift)
                        row=dict(resolution=n,ramp_cells=width,axis=axis,translation=kind,
                            shift_x=shift[0],shift_y=shift[1],shift_z=shift[2],shock_face_cell=face,mode=mode,
                            **summary,translation_surface_mask_exact=comparison['surface_mask_exact'],
                            translation_zone_mask_exact=comparison['zone_mask_exact'],
                            translation_surface_fields_pass=comparison['surface_fields_pass'],
                            translation_surface_mismatched_cells=comparison['surface_mask_mismatched_cells'])
                        all_rows.append(row);details.append(dict(case=row,translation_comparison=comparison))
                print(f'{n}³ ramp={width:g}, axis={axis}: periodic translations checked.',flush=True)
        write_csv(folder/'cases.csv',all_rows)
        write_csv(folder/'reference_profile.csv',[{key:float(values[i]) for key,values in first_profile.items()} for i in range(n)])
        controls=[r for r in all_rows if r['mode']=='halo_control'];native_rows=[r for r in all_rows if r['mode']=='native']
        summary=dict(resolution=n,cases=len(all_rows),
            native_translation_invariant=all(r['translation_surface_mask_exact'] and r['translation_zone_mask_exact'] and r['translation_surface_fields_pass'] for r in native_rows),
            native_full_column_coverage=all(r['covered_columns']==n*n and r['multiply_sampled_columns']==0 for r in native_rows),
            halo_translation_invariant=all(r['translation_surface_mask_exact'] and r['translation_zone_mask_exact'] and r['translation_surface_fields_pass'] for r in controls),
            halo_full_column_coverage=all(r['covered_columns']==n*n and r['multiply_sampled_columns']==0 for r in controls),
            halo_locations_match_known_planes=all(r['maximum_periodic_position_error_cells'] is not None and r['maximum_periodic_position_error_cells']<=1e-5 for r in controls),
            halo_mach_and_density_match_rh=all(r['all_surface_mach_valid'] and r['all_surface_mach_matches_rh'] and r['all_surface_density_matches_rh'] for r in controls))
        reports.append(summary)
        (folder/'details.json').write_text(json.dumps(dict(summary=summary,cases=details),indent=2,allow_nan=False)+'\n')
        make_figure(folder,all_rows,first_profile,n,args.mach)
    unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    report=dict(audit_completed=True,backend=jax.default_backend(),jax=jax.__version__,python=platform.python_version(),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        mach=args.mach,halo_cells=args.halo,ramp_cells=args.ramp_cells,resolutions=reports,
        source_files_unchanged=unchanged,source_sha256=hashes,
        production_method_changed=False,simulation_evolved=False,
        scope='Static axis-aligned periodic RH-jump/controlled-ramp translations with a smooth expansive return. Halo is an audit control, not a production correction; no oblique/curved completeness, turbulent convergence or performance claim.')
    report['positive_controls_passed']=all(r['halo_translation_invariant'] and r['halo_full_column_coverage'] and r['halo_mach_and_density_match_rh'] and r['halo_locations_match_known_planes'] for r in reports)
    (args.output_dir/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2),flush=True)
    if not unchanged:
        raise AssertionError('Analysis source changed during audit.')
    if not report['positive_controls_passed']:
        raise AssertionError('Periodic halo positive controls failed; inspect audit.json before interpreting native failures.')
    return report


def argument_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolutions',nargs='+',type=int,default=[32])
    parser.add_argument('--ramp-cells',nargs='+',type=float,default=[0.,2.])
    parser.add_argument('--mach',type=float,default=5.)
    parser.add_argument('--halo',type=int,default=12)
    parser.add_argument('--output-dir',type=Path,required=True)
    return parser


if __name__=='__main__':
    run(argument_parser().parse_args())
