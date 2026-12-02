"""Read-only evidence checks and fixed views of the four-wind application.

Groups describe detected geometry. Source neighborhoods are diagnostic windows,
may overlap, and never assign source ownership or physical shock identities.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_tracked_run import bind_segments
from experiments.turbulence.animate_segment_history import segment_color
from experiments.turbulence.audit_pilot_comparison import compare_saved
from experiments.turbulence.check_periodic_streaming import reproduction_difference
from experiments.turbulence.four_wind_integration import FourWindHistory, validate_four_wind_catalog
from experiments.turbulence.four_wind_setup import source_history, discrete_budget
from experiments.turbulence.group_periodic import sorted_edges
from experiments.turbulence.review_evolution import read_table
from experiments.turbulence.review_live_energy import check_fingerprints, validate_metadata
from experiments.turbulence.review_periodic_energy import segment_summaries
from experiments.turbulence.periodic_group_energy import PeriodicEnergyAccumulator, check_energy_sequence
from experiments.turbulence.periodic_group_power import group_measurements
from experiments.turbulence.review_periodic_power import compare_measurements, load_catalog
from experiments.turbulence.run_four_wind_pilot import compare_source_planes
from experiments.turbulence.tracking_products import load_delta
from experiments.turbulence.wind_energy_products import load_energy_event
from experiments.turbulence.wind_integration import periodic_distance


def review(root):
    review_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    root = Path(root)
    metadata = json.loads((root/'metadata.json').read_text())
    reports = {name:json.loads((root/(name+'.json')).read_text()) for name in
               ('equivalence','checks','tracking_equivalence','energy_equivalence')}
    if metadata['status'] != 'complete' or metadata.get('catalog_schema') != 6 or not all(r['passed'] for r in reports.values()):
        raise ValueError('Require a complete accepted schema-6 four-wind run.')
    fingerprints = check_fingerprints(metadata['source_sha256'])
    for key in ('tracking_equivalence','energy_equivalence'):
        for field in ('input_sha256','source_sha256'):
            fingerprints.update(check_fingerprints(reports[key][field]))
    primary = compare_saved(root)
    if not primary['summary']['saved_products_pass_strict_policy']:
        raise ValueError('Copied primary products fail strict checks.')
    fingerprints.update(primary['input_sha256'])
    times = np.asarray(metadata['actual_times']); n = metadata['num_cells']; dx = 1/n
    if len(times) != len(metadata['requested_times']) or np.any(np.diff(times)<=0):
        raise ValueError('Invalid event schedule.')
    np.testing.assert_allclose(times,metadata['requested_times'],rtol=0,atol=1e-6)
    planes_check = compare_source_planes(root,times)
    flow = read_table(root/'online/flow_history.csv')
    np.testing.assert_array_equal(flow['time'],times)
    expected = source_history(times,metadata['source_start_times'],metadata['discrete_mass_rates'],
        metadata['prescribed_discrete_mechanical_powers'],flow['mass'][0])
    with (root/'source_history.csv').open() as stream:
        observed = list(csv.DictReader(stream))
    text = [{k:str(v) for k,v in row.items()} for row in expected]
    if observed != text:
        raise ValueError('Source ledger differs from activation/budget arithmetic.')
    mass_error = max(abs(a-b['expected_mass'])/flow['mass'][0] for a,b in zip(flow['mass'],expected))
    if mass_error > 1e-5 or np.any(flow['density_min']<=0) or np.any(flow['pressure_min']<=0):
        raise ValueError('Flow health or prescribed injection mass fails.')
    axis = (np.arange(n)+.5)/n
    centers = np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),axis=-1)
    budget = discrete_budget(centers,dx,metadata['injection_radius'],metadata['actual_wind_mass_parameter'],
        metadata['wind_terminal_velocity'],metadata['source_strengths'])
    for key in ('injection_cell_counts','discrete_mass_rates','prescribed_discrete_mechanical_powers'):
        np.testing.assert_allclose(budget[key],metadata[key],rtol=1e-14,atol=0)
    directories = (root/'online/tracking',root/'offline_tracking_reference')
    for side, directory in enumerate(directories):
        validate_metadata(json.loads((directory/'energy/metadata.json').read_text()),
                          json.loads((directory/'metadata.json').read_text()),len(times),live=side==0)
    history = FourWindHistory(support_backend='reference')
    accumulators = [PeriodicEnergyAccumulator(),PeriodicEnergyAccumulator()]
    sequence = []; deltas = []; frames = []; observations = []; relationships = []
    events = []; maximum_score_roundoff = 0.; exact = 0
    for event,time in enumerate(times):
        catalogs = [load_catalog(root/side/f'surfaces_{event:04d}.npz') for side in ('online','offline_reference')]
        for catalog in catalogs:
            box,shape,spacing = validate_four_wind_catalog(catalog)
            if float(catalog['time']) != time or not np.array_equal(shape,[n]*3) or spacing != dx:
                raise ValueError('Catalog time/grid differs.')
            for key,other in (('source_positions','source_positions'),('source_start_times','source_start_times'),
                              ('source_strengths','source_strengths'),('injection_radius','injection_radius')):
                np.testing.assert_array_equal(catalog[key],metadata[other])
        replayed = history.push(catalogs[0]); partition = replayed.pop('partition')
        saved = load_delta(directories[0],event)
        for key in replayed.keys()-{'adjacent_records'}:
            if replayed[key] != saved[key]: raise ValueError(f'Tracking {key} differs at event {event}.')
        maximum_score_roundoff = max(maximum_score_roundoff,reproduction_difference(replayed['adjacent_records'],saved['adjacent_records']))
        exact += replayed == saved
        labels = partition['labels']
        with np.load(directories[0]/f'partition_{event:04d}.npz') as archive:
            for key,value in partition.items():
                np.testing.assert_array_equal(sorted_edges(value) if key=='edges' else value,
                                              sorted_edges(archive[key]) if key=='edges' else archive[key])
        energy_rows = [load_energy_event(directory/'energy',event) for directory in directories]
        compare_measurements(*energy_rows,exact=True)
        for side,directory in enumerate(directories):
            with np.load(directory/f'partition_{event:04d}.npz') as archive: side_labels=archive['labels'].copy()
            change = load_delta(directory,event)
            measured = group_measurements(catalogs[side],side_labels,change['nodes'])
            for row in measured: row.update(event=event,time=float(time))
            compare_measurements(energy_rows[side],accumulators[side].push(measured,change),exact=True)
        sequence.append(energy_rows[0]); deltas.append(saved)
        frame = dict(time=float(time),positions=catalogs[0]['positions'],box=box,dx=dx)
        frame['segment_ids'] = bind_segments(frame,saved,labels,event)
        plane_path = root/'online'/f'source_planes_{event:04d}.npz'
        with np.load(plane_path) as planes:
            fields=planes['fields'].copy(); coordinates=planes['actual_coordinates'].copy()
        if fields.shape!=(4,5,n,n) or not np.isfinite(fields).all() or np.any(fields[:,:2]<=0):
            raise ValueError('Invalid source-level flow planes.')
        frame.update(source_planes=fields,plane_coordinates=coordinates,active=catalogs[0]['source_active'].copy())
        frames.append(frame); observations.extend(saved['group_statistics']); relationships.extend(saved['relationships'])
        groups,counts=np.unique(labels[labels>=0],return_counts=True)
        distances=np.stack([periodic_distance(frame['positions'],p,box) for p in metadata['source_positions']],axis=1)
        nearest=np.argmin(distances,axis=1)
        neighborhoods=[]
        for i,p in enumerate(metadata['source_positions']):
            local=periodic_distance(frame['positions'],p,box)<=.125
            ids=frame['segment_ids'][local]
            neighborhoods.append(dict(source=i+1,radius=.125,samples=int(local.sum()),
                geometric_segments=sorted(map(int,np.unique(ids[ids>=0]))),
                ungrouped_samples=int((ids<0).sum()),
                minimum_detected_distance=float(distances[:,i].min()) if len(distances) else None,
                nearest_source_region_segments=sorted(map(int,np.unique(frame['segment_ids'][(nearest==i)&(frame['segment_ids']>=0)]))),
                ownership_established=False))
        events.append(dict(event=event,time=float(time),selected_samples=len(labels),
            retained_groups=len(groups),retained_samples=int((labels>=0).sum()),ungrouped_samples=int((labels<0).sum()),
            largest_group_fraction_of_selected=float(counts.max(initial=0)/len(labels)) if len(labels) else None,
            unknown_endpoints=int((~catalogs[0]['sample_positions_valid']).sum()),
            upstream_inside_active_sources=int(catalogs[0]['upstream_inside_any_source'].sum()),
            downstream_inside_active_sources=int(catalogs[0]['downstream_inside_any_source'].sum()),
            source_neighborhoods=neighborhoods))
        for path in (plane_path,root/'offline_reference'/plane_path.name,root/'source_history.csv'):
            fingerprints[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    if history.finish()!=json.loads((directories[0]/'finish.json').read_text()):
        raise ValueError('Tracking final counters differ.')
    ledgers=segment_summaries(sequence)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=review_sha:
        raise ValueError('Review source changed during execution.')
    summary=dict(review_passed=True,num_cells=n,backend=metadata['backend'],events=len(times),
        primary_fields_checked=len(primary['comparisons']),primary_fields_exact=sum(r['exact'] for r in primary['comparisons']),
        **planes_check,reference_tracking_decisions_match=True,exact_tracking_events=exact,
        candidate_score_max_absolute_difference=maximum_score_roundoff,
        fresh_power_energy_reduction_match=True,batch_check=check_energy_sequence(sequence,deltas),
        recorded_final_gas_state_exact=reports['equivalence']['final_gas_state_exact'],
        final_full_state_independently_rechecked=False,mass_max_relative_error=float(mass_error),
        segments=len(ledgers),single_observation_segments=sum(r['observations']==1 for r in ledgers),
        continued_segments=sum(r['observations']>1 for r in ledgers),
        longest_accepted_segment_duration=max([r['observed_duration'] for r in ledgers]+[0.]),
        relationship_counts=dict(Counter(r['status']+':'+r['kind'] for r in relationships)),
        final_event=events[-1],final_active_segment_ledgers=[r for r in ledgers if r['present_at_final_event']],
        physical_identity_established=False,source_ownership_established=False,
        scope='Copied-product and reference-model checks, fixed geometric neighborhood summaries and measured segment energy; not completeness, physical identities, wind-only energy, stationarity or convergence.',
        input_sha256=fingerprints,source_sha256={str(Path(__file__)):review_sha})
    return dict(metadata=metadata,frames=frames,sequence=sequence,ledgers=ledgers,events=events,relationships=relationships,summary=summary)


def context_figure(data,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    frames=data['frames']; meta=data['metadata']; times=np.array([f['time'] for f in frames])
    targets=(.24375,.35,.45)
    indices=sorted(set(int(np.argmin(abs(times-t))) for t in targets))
    limits=(min(frames[i]['source_planes'][:2,0].min() for i in indices),
            max(frames[i]['source_planes'][:2,0].max() for i in indices))
    fig,axes=plt.subplots(len(indices),2,figsize=(10,4*len(indices)),squeeze=False)
    for row,i in enumerate(indices):
        f=frames[i]; p=f['positions'];ids=f['segment_ids']
        for plane,ax in enumerate(axes[row]):
            image=ax.imshow(f['source_planes'][plane,0].T,origin='lower',extent=(0,1,0,1),cmap='Greys',norm=LogNorm(*limits))
            z=f['plane_coordinates'][plane]
            mask=np.abs((p[:,2]-z+.5)%1-.5)<=f['dx']/2
            colors=np.asarray([segment_color(int(s)) for s in ids[mask]]).reshape(-1,3)
            ax.scatter(p[mask,0],p[mask,1],c=colors,s=5,linewidths=0)
            for j,source in enumerate(meta['source_positions']):
                if abs(source[2]-meta['source_positions'][2*plane][2])<1e-12:
                    active=f['time']>=meta['source_start_times'][j]
                    ax.scatter(*source[:2],marker='*',s=90,c='gold' if active else 'white',edgecolors='black')
                    ax.annotate(f'S{j+1}',source[:2],xytext=(5,5),textcoords='offset points')
            ax.set(xlabel='x',ylabel='y',title=f"t={f['time']:.5f}; XY at z={z:.5f}",xlim=(0,1),ylim=(0,1),aspect='equal')
    colorbar_axis=fig.add_axes((.88,.20,.025,.60))
    fig.colorbar(image,cax=colorbar_axis,label='Gas density (code units)')
    fig.suptitle(f"Four staggered winds in driven turbulence | {meta['num_cells']}³ | {meta['backend']}",fontsize=14,y=.98)
    fig.text(.08,.02,'Density slices + detected samples within half a cell of each plane. Colors: geometric segments; gray: ungrouped.\n'
             'Original points, no smoothing or source ownership. Periodic coordinate cuts can split a connected group.',fontsize=9)
    fig.subplots_adjust(left=.08,right=.83,bottom=.09,top=.93,hspace=.3)
    fig.savefig(path,dpi=140);plt.close(fig)


def run(args):
    data=review(args.run_dir);args.output_dir.mkdir(parents=True,exist_ok=False)
    context_figure(data,args.output_dir/'source_level_context.png')
    for name,value in (('event_geometry_summary',data['events']),('segment_energy_summary',data['ledgers']),('local_review',data['summary'])):
        (args.output_dir/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in data['summary'].items() if k not in ('input_sha256','final_active_segment_ledgers','final_event','batch_check')},indent=2))
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args())
