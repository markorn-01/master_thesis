"""Conservative periodic segment tables from already checked adjacent matches.

Only continuations accepted at both gates propagate a segment ID. This is
saved-data assembly, not new matching, delayed support or physical identity.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.astrolink.event_history import assemble_history
from experiments.turbulence.animate_groups import load_group_frames
from experiments.turbulence.review_matches import load_records
from experiments.wind_bubble.build_group_history_table import statistics


def checked_graph(groups,times,records):
    """Use the established policy and verify no future event rewrites its past."""
    graph=assemble_history(groups,times,records)
    for stop in range(1,len(times)+1):
        prefix=assemble_history(groups[:stop],times[:stop],
            [r for r in records if r['parent_event']<stop-1])
        if (prefix['nodes']!=[n for n in graph['nodes'] if n['event']<stop]
                or prefix['events']!=[e for e in graph['events'] if e['child_event']<stop]):
            raise AssertionError('Future observations changed an earlier segment decision.')
    for segment in range(graph['segment_count']):
        nodes=[n for n in graph['nodes'] if n['segment_id']==segment]
        if not nodes or nodes[0]['inherited'] or any(not n['inherited'] for n in nodes[1:]):
            raise AssertionError('A segment must start once and continue only by inheritance.')
        if any(b['event']!=a['event']+1 for a,b in zip(nodes,nodes[1:])):
            raise AssertionError('A segment cannot bridge an unobserved/unaccepted interval.')
        for a,b in zip(nodes,nodes[1:]):
            if not any(e['kind']=='continuation' and e['status']=='shared' and
                       e['parents']==[a['node_id']] and e['children']==[b['node_id']] for e in graph['events']):
                raise AssertionError('An inherited ID has no shared adjacent continuation.')
    return graph


def sample_segment_ids(labels,nodes):
    """Map current rows once; preserve negative grouping statuses."""
    labels=np.asarray(labels)
    groups=sorted(map(int,np.unique(labels[labels>=0])))
    if sorted(n['group'] for n in nodes)!=groups or len({n['segment_id'] for n in nodes})!=len(nodes):
        raise ValueError('Require exactly one distinct segment for each current group.')
    result=labels.astype(np.int32,copy=True)
    for node in nodes:
        if node['segment_id']<0:raise ValueError('Segment IDs must be nonnegative.')
        result[labels==node['group']]=node['segment_id']
    return result


def event_rows(catalog,labels,nodes,index):
    """Use the existing checked group statistics with source-free catalogs."""
    enriched=[]
    for node in nodes:
        rows=np.flatnonzero(labels==node['group'])
        valid=catalog['mach_valid'][rows]&np.isfinite(catalog['mach'][rows])&(catalog['mach'][rows]>0)
        values=catalog['mach'][rows][valid]
        enriched.append(dict(node,surface_samples=len(rows),valid_mach_samples=int(valid.sum()),
            median_mach=float(np.median(values)) if len(values) else None,
            upstream_inside_source=int(catalog['upstream_inside_any_source'][rows].sum()),
            downstream_inside_source=int(catalog['downstream_inside_any_source'][rows].sum())))
    return statistics(catalog,labels,enriched,index)


def write_rows(path,rows,empty_fields):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else empty_fields)
        writer.writeheader();writer.writerows(rows)


def build(root,groups,matches,output):
    root,groups,matches,output=map(Path,(root,groups,matches,output))
    frames,_=load_group_frames(root,groups);intervals,match_report=load_records(matches)
    if len(frames)!=match_report['events']:raise ValueError('Different segment and match schedules.')
    records=[]
    for i,interval in enumerate(intervals):
        if (interval['parent_event']!=i or interval['child_event']!=i+1
                or interval['parent_time']!=frames[i]['time'] or interval['child_time']!=frames[i+1]['time']):
            raise ValueError('Adjacent matches do not refer to these saved states.')
        for gate in interval['gates']:
            if gate['periodic']['parameters'].get('periodic_box')!=frames[i]['box'].tolist():
                raise ValueError('Segment input must use the matching periodic geometry.')
            records.append(dict(parent_event=i,child_event=i+1,gate_reference_cells=gate['gate_reference_cells'],
                                result=gate['periodic']))
    times=[e['time'] for e in frames]
    group_ids=[sorted(map(int,np.unique(e['periodic_labels'][e['periodic_labels']>=0]))) for e in frames]
    graph=checked_graph(group_ids,times,records)
    output.mkdir(parents=True,exist_ok=False)
    lookup={n['node_id']:n for n in graph['nodes']}
    relationships=[dict(e,available_event=e['child_event'],available_time=times[e['child_event']],
        parent_segments=[lookup[n]['segment_id'] for n in e['parents']],
        child_segments=[lookup[n]['segment_id'] for n in e['children']],
        propagates_segment_id=e['status']=='shared' and e['kind']=='continuation') for e in graph['events']]
    rows=[];accounting=[];tied=[]
    for i,e in enumerate(frames):
        with np.load(e['surface_path'],allow_pickle=False) as archive:
            catalog={key:archive[key].copy() for key in archive.files}
        nodes=[n for n in graph['nodes'] if n['event']==i];labels=e['periodic_labels']
        current,counts=event_rows(catalog,labels,nodes,i)
        for row in current:
            incoming=[r for r in relationships if row['node_id'] in r['children']]
            row['segment_label']=f"T{row['segment_id']:02d}"
            if row['inherited']:reason='shared_continuation'
            elif any(r['status']=='shared' and r['kind']!='continuation' for r in incoming):reason='shared_branch_new_segment'
            elif any(r['status']=='distance_specific' for r in incoming):reason='gate_specific_no_inheritance'
            else:reason='new_no_shared_continuation'
            row['start_reason']=reason
        sample_ids=sample_segment_ids(labels,nodes)
        if sum(r['surface_samples'] for r in current)!=int((sample_ids>=0).sum()):
            raise AssertionError('Segment table omitted or duplicated retained samples.')
        np.savez_compressed(output/f'segments_{i:04d}.npz',time=e['time'],group_labels=labels,sample_segment_ids=sample_ids)
        rows.extend(current);accounting.append(counts)
        if i:
            for gate in intervals[i-1]['gates']:
                result=gate['periodic']
                for candidate in result['selection']['ambiguous']:
                    tied.append(dict(parent_event=i-1,child_event=i,available_event=i,available_time=e['time'],
                        gate_reference_cells=gate['gate_reference_cells'],candidate=result['candidates'][candidate],
                        propagates_segment_id=False))
    summaries=[]
    for segment in range(graph['segment_count']):
        observations=[r for r in rows if r['segment_id']==segment]
        summaries.append(dict(segment_id=segment,segment_label=f'T{segment:02d}',
            first_event=observations[0]['event'],last_event=observations[-1]['event'],
            first_time=observations[0]['time'],last_time=observations[-1]['time'],
            observations=len(observations),accepted_intervals=len(observations)-1,
            observed_duration=observations[-1]['time']-observations[0]['time']))
    for name,value in (('graph',graph),('group_history',rows),('event_accounting',accounting),
                       ('relationships',relationships),('ambiguous_candidates',tied),('segment_summary',summaries)):
        (output/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    write_rows(output/'group_history.csv',rows,['node_id','event','time','group','segment_id'])
    write_rows(output/'segment_summary.csv',summaries,['segment_id','observations'])
    write_rows(output/'event_accounting.csv',accounting,['event','time','detected_samples'])
    inherited=sum(r['inherited'] for r in rows)
    if inherited!=sum(r['propagates_segment_id'] for r in relationships):
        raise AssertionError('Inherited observations do not match shared continuation decisions.')
    inputs=dict(match_report['input_sha256'])
    inputs[str(matches/'verification.json')]=hashlib.sha256((matches/'verification.json').read_bytes()).hexdigest()
    for p in matches.glob('interval_*.json'):inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    sources=[Path(__file__),Path('experiments/astrolink/event_history.py'),Path('experiments/astrolink/continuation_segments.py'),
        Path('experiments/wind_bubble/build_group_history_table.py'),Path('experiments/turbulence/review_matches.py'),
        Path('experiments/turbulence/animate_groups.py')]
    report=dict(passed=True,events=len(frames),group_observations=len(rows),segments=graph['segment_count'],
        inherited_observations=inherited,segments_with_continuation=sum(s['accepted_intervals']>0 for s in summaries),
        single_observation_segments=sum(s['observations']==1 for s in summaries),
        longest_segment_observations=max((s['observations'] for s in summaries),default=0),
        shared_relationships=sum(r['status']=='shared' for r in relationships),
        gate_specific_relationships=sum(r['status']=='distance_specific' for r in relationships),
        tied_candidate_records=len(tied),causal_prefix_checks=len(times),
        samples_counted_once=True,physical_identity_established=False,delayed_support_enabled=False,
        policy='Only immediately adjacent continuations accepted at both gates propagate T IDs; branches and unresolved matches start new segments.',
        input_sha256=inputs,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
        scope='Offline segment/statistics assembly from checked periodic associations. Persistent geometric segment labels are not physical shock identities; no full online tracker, new matching or energy integration.')
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if not k.endswith('sha256')},indent=2));return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('groups_dir',type=Path);parser.add_argument('matches_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();build(args.run_dir,args.groups_dir,args.matches_dir,args.output_dir)
