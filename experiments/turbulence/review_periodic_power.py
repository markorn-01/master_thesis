"""Measure instantaneous periodic group power from an accepted wind pilot.

Validate the existing run first, then reduce original catalogs/partitions.
No simulation, new groups, tracking changes or time integration is performed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_segment_history import segment_color
from experiments.turbulence.periodic_group_power import POLICY,group_measurements,periodic_patches,translate_catalog
from experiments.turbulence.review_wind_pilot import review
from experiments.turbulence.tracking_products import load_delta


def load_catalog(path):
    with np.load(path,allow_pickle=False) as archive:
        return {key:archive[key].copy() for key in archive.files}


def compare_measurements(actual,reference,*,exact=False):
    if len(actual)!=len(reference): raise ValueError('Different measurement row counts.')
    for a,b in zip(actual,reference):
        if a.keys()!=b.keys(): raise ValueError('Different measurement fields.')
        for key in a:
            if isinstance(a[key],float) and isinstance(b[key],float) and not exact:
                np.testing.assert_allclose(a[key],b[key],rtol=1e-12,atol=1e-12,err_msg=key)
            elif a[key]!=b[key]: raise ValueError('Measurement differs: '+key)


def totals(rows,event,time):
    def available_sum(key,chosen):
        values=[r[key] for r in chosen if r[key] is not None]
        return float(sum(values)) if values else None
    retained=[r for r in rows if r['group']>=0];unretained=[r for r in rows if r['group']<0]
    area=available_sum('area',rows);covered=float(sum(r['flux_covered_area'] for r in rows))
    return dict(event=event,time=time,selected_samples=sum(r['surface_samples'] for r in rows),
                retained_group_rows=len(retained),groups_without_usable_power=sum(r['measured_power'] is None for r in retained),
                retained_measured_power=available_sum('measured_power',retained),
                ungrouped_measured_power=available_sum('measured_power',unretained),
                all_selected_measured_power=available_sum('measured_power',rows),
                estimated_area=area,flux_covered_area=covered,
                usable_estimated_area_fraction=covered/area if area is not None and area>0 else None,
                unresolved_cyclic_columns=sum(r['unresolved_cyclic_columns'] for r in rows),
                unresolved_cyclic_samples=sum(r['unresolved_cyclic_samples'] for r in rows),
                invalid_geometry_samples=sum(r['invalid_geometry_samples'] for r in rows),
                source_overlap_samples=sum(r['source_overlap_samples'] for r in rows),
                unknown_endpoints=sum(r['unknown_endpoints'] for r in rows))


def translation_audit(catalog,labels,nodes):
    baseline=group_measurements(catalog,labels,nodes);shape=np.asarray(catalog['grid_shape'])
    shifts=((1,0,0),(0,1,0),(0,0,1),tuple(shape//2),tuple(shape-1))
    checks=[]
    for shift in shifts:
        moved=translate_catalog(catalog,np.asarray(shift,dtype=int))
        compare_measurements(group_measurements(moved,labels,nodes),baseline,exact=True)
        # Verify the same physical source rows represent patches after a roll,
        # rather than only testing equal sums of a uniform flux.
        for group in np.unique(labels):
            chosen=labels==group
            a=periodic_patches(catalog['grid_indices'][chosen],catalog['normals'][chosen],
                               float(catalog['grid_spacing']),shape)
            b=periodic_patches(moved['grid_indices'][chosen],moved['normals'][chosen],
                               float(catalog['grid_spacing']),shape)
            np.testing.assert_array_equal(a['weights'],b['weights'])
        checks.append(dict(shift_cells=list(map(int,shift)),measurement_rows_exact=True,representative_source_rows_exact=True))
    count=len(labels);order=np.random.default_rng(42).permutation(count)
    # These are sample fields only; geometry/source metadata is not permuted.
    metadata_keys={'grid_shape','periodic_box_size','source_positions','source_active','source_start_times'}
    shuffled={key:value[order] if isinstance(value,np.ndarray) and value.ndim and len(value)==count
              and key not in metadata_keys else value for key,value in catalog.items()}
    compare_measurements(group_measurements(shuffled,labels[order],nodes),baseline)
    return dict(passed=True,translations=checks,row_permutation_passed=True,
                permutation_rtol=1e-12,permutation_atol=1e-12,
                scope='Whole-cell periodic translations of this fixed catalog; no resampling or fluid evolution.')


def make_figure(rows,total_rows,metadata,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(12,11),sharex=True)
    segments=sorted({r['segment_id'] for r in rows if r['segment_id'] is not None})
    for segment in segments:
        selected=[r for r in rows if r['segment_id']==segment];time=[r['time'] for r in selected]
        color=segment_color(segment)
        for ax,key,scale in ((axes[0],'measured_power',1.),(axes[1],'area',1.),
                              (axes[2],'power_coverage_fraction',100.)):
            values=[np.nan if r[key] is None else scale*r[key] for r in selected]
            ax.plot(time,values,'-',color=color,lw=1.3,alpha=.9)
            full=[r for r in selected if r[key] is not None and r['fully_usable']]
            partial=[r for r in selected if r[key] is not None and not r['fully_usable']]
            ax.scatter([r['time'] for r in full],[scale*r[key] for r in full],s=13,color=[color])
            ax.scatter([r['time'] for r in partial],[scale*r[key] for r in partial],s=17,facecolors='none',edgecolors=[color])
        if selected[-1]['measured_power'] is not None and selected[-1]['event']==len(metadata['actual_times'])-1:
            axes[0].annotate(f'T{segment:02d}',(time[-1],selected[-1]['measured_power']),
                             xytext=(-3,5),textcoords='offset points',ha='right',fontsize=8,color=color)
    ungrouped=[r for r in rows if r['group']<0]
    axes[0].plot([r['time'] for r in ungrouped],[np.nan if r['measured_power'] is None else r['measured_power'] for r in ungrouped],
                 '--',c='0.5',lw=1,label='Ungrouped samples (no segment ID)')
    axes[0].legend(loc='upper left',fontsize=9)
    axes[0].set(ylabel='Measured dissipated power',title='Instantaneous group power | filled: fully usable; open: partial measurement')
    axes[1].set(ylabel='Estimated area',title='Periodic signed projected-patch area | no display-mesh area')
    axes[2].set(ylabel='Usable estimated area (%)',xlabel='Actual simulation time',ylim=(-3,103),
                title='Coverage of estimated area | unresolved geometry reported separately')
    for ax in axes:
        ax.axvline(metadata['wind_start'],ls=':',c='#c65d00',lw=1.2)
        ax.set_xlim(metadata['actual_times'][0],metadata['actual_times'][-1]);ax.grid(alpha=.22)
    fig.suptitle(f"Periodic group power | {metadata['num_cells']}³ wind/turbulence pilot | source enabled at t={metadata['wind_start']:g}",fontsize=15)
    fig.text(.07,.025,'Same T colors as the geometry/history views; colors can repeat. Groups include the pre-existing turbulent network, not wind-only heating.\n'
             'Only known, valid endpoints outside active injection are used. Missing measurements remain undefined; no missing-area correction or energy integration.\n'
             'Area/power describe the measured detected groups. They do not establish complete physical shocks or a conserved gas-energy budget.',fontsize=9)
    fig.tight_layout(rect=(0,.085,1,.95));fig.savefig(path,dpi=160);plt.close(fig)


def run(args):
    data=review(args.run_dir);root=Path(args.run_dir)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    rows=[];total_rows=[];audits=[];fingerprints=dict(data['summary']['input_sha256'])
    times=np.asarray(data['metadata']['actual_times']);start=data['metadata']['wind_start']
    selected_events={int(np.flatnonzero(times<start)[-1]),min(len(times)-1,int(np.flatnonzero(times>=start)[0])+2),len(times)-1}
    for i,time in enumerate(times):
        catalog=load_catalog(root/'online'/f'surfaces_{i:04d}.npz')
        reference=load_catalog(root/'offline_reference'/f'surfaces_{i:04d}.npz')
        partition_path=root/'online/tracking'/f'partition_{i:04d}.npz'
        with np.load(partition_path,allow_pickle=False) as archive:labels=archive['labels'].copy()
        delta=load_delta(root/'online/tracking',i)
        current=group_measurements(catalog,labels,delta['nodes'])
        compare_measurements(current,group_measurements(reference,labels,delta['nodes']),exact=True)
        for row in current:row.update(event=i,time=float(time))
        if sum(r['surface_samples'] for r in current)!=len(catalog['positions']):
            raise AssertionError('Power partition lost or duplicated samples.')
        rows.extend(current);total_rows.append(totals(current,i,float(time)))
        if i in selected_events:
            audits.append(dict(event=i,time=float(time),**translation_audit(catalog,labels,delta['nodes'])))
        for path in (partition_path,root/'offline_reference'/f'surfaces_{i:04d}.npz'):
            fingerprints[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name,records in (('group_power_history.csv',rows),('selected_power_summary.csv',total_rows)):
        with (args.output_dir/name).open('x',newline='') as stream:
            if records:
                writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (args.output_dir/'group_power_history.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    make_figure(rows,total_rows,data['metadata'],args.output_dir/'periodic_group_power.png')
    retained=[r for r in rows if r['group']>=0]
    final=[r for r in rows if r['event']==len(times)-1]
    report=dict(passed=True,events=len(times),retained_group_observations=len(retained),
                ungrouped_observations=sum(r['group']<0 for r in rows),
                observations_with_usable_power=sum(r['measured_power'] is not None for r in retained),
                fully_usable_observations=sum(r['fully_usable'] for r in retained),
                unresolved_cyclic_columns_over_events=sum(r['unresolved_cyclic_columns'] for r in rows),
                online_offline_measurement_rows_exact=True,all_selected_samples_accounted_once=True,
                translation_controls=audits,final_measurements=final,final_selected_summary=total_rows[-1],
                policy=POLICY,simulation_evolved=False,grouping_changed=False,tracking_changed=False,
                energy_integration=False,physical_identity_established=False,source_ownership_established=False,
                input_sha256=fingerprints,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    (Path(__file__),Path('experiments/turbulence/periodic_group_power.py'),
                     Path('experiments/turbulence/review_wind_pilot.py'),Path('experiments/wind_bubble/group_power.py'))},
                scope='Postprocessed instantaneous measured periodic group power; not in-simulation power, time-integrated energy or independent validation of turbulent physical shocks.')
    for name,sha in fingerprints.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Readback input changed during reduction: '+name)
    (args.output_dir/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('passed','events','retained_group_observations',
                'observations_with_usable_power','fully_usable_observations','unresolved_cyclic_columns_over_events',
                'online_offline_measurement_rows_exact','final_selected_summary')},indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args())
