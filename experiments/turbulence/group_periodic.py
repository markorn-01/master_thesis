"""Saved-state periodic spatial grouping; no temporal association or physics.

Use the established proximity/signed-normal graph with its frozen thresholds.
Check partitions under translations and independent minimum-image edge tests.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.astrolink.shock_connectivity import connectivity_partition
from experiments.astrolink.surface_history import HistorySettings
from experiments.turbulence.animate_spatial import load_events


def canonical_membership(labels):
    """Use each component's first row as its name; preserve negative statuses."""
    labels=np.asarray(labels)
    result=labels.copy()
    for label in np.unique(labels[labels>=0]):
        rows=np.flatnonzero(labels==label);result[rows]=rows[0]
    return result


def sorted_edges(edges):
    edges=np.sort(np.asarray(edges,dtype=np.int64).reshape(-1,2),axis=1)
    return edges[np.lexsort((edges[:,1],edges[:,0]))] if len(edges) else edges


def reference_edges(positions,normals,dx,box,*,radius_cells=1.5,normal_angle=60.,block=128):
    """Independent blocked all-pairs check, without a spatial search tree."""
    p=np.asarray(positions,dtype=float);n=np.asarray(normals,dtype=float)
    length=np.linalg.norm(n,axis=1)
    good=np.isfinite(p).all(axis=1)&np.isfinite(n).all(axis=1)&np.isfinite(length)&(length>0)
    rows=np.flatnonzero(good);p=p[rows];n=n[rows]/length[rows,None]
    accepted=[];radius2=(radius_cells*dx)**2;cosine=np.cos(np.deg2rad(normal_angle))
    for start in range(0,len(p),block):
        stop=min(start+block,len(p))
        delta=p[start:stop,None,:]-p[None,:,:]
        delta-=box*np.floor(delta/box+.5)
        distance2=np.einsum('ijk,ijk->ij',delta,delta)
        alignment=np.einsum('ik,jk->ij',n[start:stop],n)
        left,right=np.nonzero((distance2<=radius2)&(alignment>=cosine))
        left+=start;keep=left<right
        accepted.append(np.column_stack((rows[left[keep]],rows[right[keep]])))
    return sorted_edges(np.concatenate(accepted) if accepted else np.empty((0,2),int))


def partition_statistics(partition):
    labels=partition['labels'];sizes=partition['component_sizes']
    groups=np.unique(labels[labels>=0])
    return dict(raw_components=len(sizes),retained_groups=len(groups),
        retained_samples=int((labels>=0).sum()),small_component_samples=int((labels==-1).sum()),
        invalid_geometry_samples=int((labels==-2).sum()),largest_component=int(sizes.max()) if len(sizes) else 0,
        retained_sizes_descending=sorted([int((labels==g).sum()) for g in groups],reverse=True))


def group_sequence(root,output):
    root,output=Path(root),Path(output)
    events,_,_,_=load_events(root)
    settings=HistorySettings()
    options=dict(radius_cells=settings.grouping_radius_cells,max_angle_degrees=settings.normal_angle,
                 min_display_size=settings.min_group_samples)
    output.mkdir(parents=True,exist_ok=False)
    review_events=[int(np.argmin([abs(e['time']-t) for e in events])) for t in (.10,.25,.50)]
    translations=np.array([[.5,0,0],[0,.5,0],[0,0,.5],[.25,.25,.25],[.125,.375,.625]])
    records=[];hashes={}
    for i,e in enumerate(events):
        path=e['surface_path'];hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as c:normals=c['normals'].copy()
        p=e['positions'];box=e['box'];dx=e['dx']
        native=connectivity_partition(p,normals,dx,**options)
        periodic=connectivity_partition(p,normals,dx,periodic_box=box,**options)
        raw_key=canonical_membership(periodic['raw_labels']);display_key=canonical_membership(periodic['labels'])
        edges=sorted_edges(periodic['edges']);shift_results=[]
        for translation in translations:
            shifted=connectivity_partition(np.mod(p+translation*box,box),normals,dx,periodic_box=box,**options)
            shift_results.append(dict(shift_box_fractions=translation.tolist(),
                raw_membership_exact=bool(np.array_equal(raw_key,canonical_membership(shifted['raw_labels']))),
                retained_membership_exact=bool(np.array_equal(display_key,canonical_membership(shifted['labels']))),
                edge_set_exact=bool(np.array_equal(edges,sorted_edges(shifted['edges'])))))
        native_set=set(map(tuple,sorted_edges(native['edges'])))
        periodic_set=set(map(tuple,edges))
        additional=np.array(sorted(periodic_set-native_set),dtype=int).reshape(-1,2)
        displacement=np.abs(p[additional[:,0]]-p[additional[:,1]]) if len(additional) else np.empty((0,3))
        extra_edges_cross_seam=bool(np.all(np.any(displacement>box/2,axis=1)))
        raw_checks=None;permutation_check=None
        if i in review_events:
            expected=reference_edges(p,normals,dx,box,radius_cells=settings.grouping_radius_cells,
                                     normal_angle=settings.normal_angle)
            raw_checks=dict(all_pairs_reference_edges=len(expected),tree_edges=len(edges),
                            exact_edge_agreement=bool(np.array_equal(edges,expected)))
            order=np.random.default_rng(42).permutation(len(p))
            shuffled=connectivity_partition(p[order],normals[order],dx,periodic_box=box,**options)
            restored=np.empty_like(shuffled['raw_labels']);restored[order]=shuffled['raw_labels']
            permutation_check=bool(np.array_equal(raw_key,canonical_membership(restored)))
        row=dict(event=i,time=e['time'],surface_samples=len(p),native=partition_statistics(native),
            periodic=partition_statistics(periodic),additional_seam_edges=len(additional),
            native_edges_preserved=native_set.issubset(periodic_set),
            every_added_edge_crosses_seam=extra_edges_cross_seam,translations=shift_results,
            independent_reference=raw_checks,row_permutation_invariant=permutation_check)
        row['passed']=bool(row['native_edges_preserved'] and extra_edges_cross_seam
            and all(all(s[k] for k in ('raw_membership_exact','retained_membership_exact','edge_set_exact')) for s in shift_results)
            and (raw_checks is None or raw_checks['exact_edge_agreement']) and permutation_check is not False)
        for mode,partition in (('native',native),('periodic',periodic)):
            np.savez_compressed(output/f'{mode}_groups_{i:04d}.npz',time=e['time'],
                **{k:partition[k] for k in ('labels','raw_labels','eligible_rows','component_sizes','edges')})
        records.append(row)
        print(f"event {i}, t={e['time']:.3f}: groups {row['native']['retained_groups']} -> {row['periodic']['retained_groups']}; passed={row['passed']}",flush=True)
    for name in ('metadata.json','online/flow_history.csv','online/history.csv'):
        path=root/name;hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    sources=[Path(__file__),Path('experiments/astrolink/shock_connectivity.py'),
             Path('experiments/astrolink/surface_history.py'),Path('experiments/turbulence/animate_spatial.py'),
             Path('experiments/turbulence/review_evolution.py')]
    report=dict(passed=all(r['passed'] for r in records),events=len(events),review_events=review_events,
        settings=options,boundary='periodic minimum-image distances; signed normal agreement unchanged',
        cases=records,translations_per_event=len(translations),input_sha256=hashes,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        partition_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('*_groups_*.npz')},
        neighbor_implementation_reference='https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html',
        temporal_tracking=False,physical_object_identity_established=False,
        scope='Offline geometric connectivity on saved detected samples. Translation/edge checks do not prove physical shock-object separation, temporal identity, or completeness.')
    (output/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (output/'group_counts.csv').open('w',newline='') as stream:
        names=['event','time','surface_samples','native_raw_components','periodic_raw_components',
               'native_groups','periodic_groups','periodic_retained_samples','periodic_small_samples','additional_seam_edges']
        writer=csv.DictWriter(stream,fieldnames=names);writer.writeheader()
        for row in records:
            writer.writerow(dict(event=row['event'],time=row['time'],surface_samples=row['surface_samples'],
                native_raw_components=row['native']['raw_components'],periodic_raw_components=row['periodic']['raw_components'],
                native_groups=row['native']['retained_groups'],periodic_groups=row['periodic']['retained_groups'],
                periodic_retained_samples=row['periodic']['retained_samples'],periodic_small_samples=row['periodic']['small_component_samples'],
                additional_seam_edges=row['additional_seam_edges']))
    if not report['passed']:raise AssertionError('Periodic grouping validation failed; inspect verification.json.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();group_sequence(args.run_dir,args.output_dir)
