"""Compare a completed independent replay with the immutable dense batch result."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_cadence_tracking import check_fingerprints,load_review
from experiments.turbulence.group_periodic import sorted_edges
from experiments.turbulence.match_periodic import compare_decisions


def reproduction_difference(a,b):
    """Complete-record precision check; structural/discrete changes are errors."""
    if isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():raise AssertionError('Matcher record keys differ.')
        return max((reproduction_difference(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,list):
        if not isinstance(b,list) or len(a)!=len(b):raise AssertionError('Matcher record lengths differ.')
        return max((reproduction_difference(x,y) for x,y in zip(a,b)),default=0.)
    if a==b:return 0.
    if (type(a) not in (int,float) or type(b) not in (int,float)
            or not np.isfinite([a,b]).all()):raise AssertionError('Discrete matcher record differs.')
    difference=abs(a-b)
    if difference>1e-12:raise AssertionError('Matcher record exceeds reproduction precision.')
    return difference


def check(root,comparison,replay):
    root,comparison,replay=map(Path,(root,comparison,replay))
    report=json.loads((replay/'replay.json').read_text())
    if not report['replay_completed'] or report['reference_histories_loaded'] or report['batch_comparison_performed']:
        raise ValueError('Require the completed independent replay before loading references.')
    check_fingerprints(report['input_sha256']);check_fingerprints(report['source_sha256'])
    check_fingerprints(report['output_sha256'],replay)
    frames,rows,relationships,graph,accounting,_=load_review(root,comparison)
    dense=json.loads((comparison/'dense.json').read_text())
    if len(frames)!=report['events']:raise ValueError('Replay and batch schedules differ.')
    nodes_seen=[];events_seen=[];rel_seen=[];stats_seen=[];gates_checked=0;full_exact=0;partition_checks=0;maximum_roundoff=0.
    for i,frame in enumerate(frames):
        with gzip.open(replay/f'event_{i:04d}.json.gz','rt') as stream:delta=json.load(stream)
        if delta['event']!=i or delta['time']!=frame['time'] or delta['support_records']:
            raise AssertionError('Wrong event/time or unrequested delayed support.')
        expected_nodes=[n for n in graph['nodes'] if n['event']==i]
        expected_rows=[r for r in rows if r['event']==i]
        expected_events=[e for e in graph['events'] if e['child_event']==i]
        expected_rel=[e for e in relationships if e['available_event']==i]
        for key,expected in (('nodes',expected_nodes),('group_statistics',expected_rows),
                             ('tracking_events',expected_events),('relationships',expected_rel),('accounting',accounting[i])):
            if delta[key]!=expected:raise AssertionError(f'Incremental {key} differs at event {i}.')
        if any(r['available_event']!=i or r['child_event']!=i for r in delta['relationships']):
            raise AssertionError('Future relationship emitted.')
        with np.load(replay/f'partition_{i:04d}.npz',allow_pickle=False) as actual, \
             np.load(comparison/'groups'/f'periodic_groups_{i:04d}.npz',allow_pickle=False) as expected:
            for key in expected.files:
                a,b=(sorted_edges(actual[key]),sorted_edges(expected[key])) if key=='edges' else (actual[key],expected[key])
                if not np.array_equal(a,b):raise AssertionError(f'Partition {key} differs at event {i}.')
        partition_checks+=1
        if len(delta['adjacent_records'])!=(2 if i else 0):raise AssertionError('Wrong number of adjacent gate records.')
        if i:
            for number,(actual,expected) in enumerate(zip(delta['adjacent_records'],dense['intervals'][i-1]['gates'])):
                if (actual['parent_event']!=i-1 or actual['child_event']!=i or actual['gate_index']!=number
                        or actual['gate_reference_cells']!=expected['gate_physical']*64):
                    raise AssertionError('Adjacent record refers to a different interval/gate.')
                result=compare_decisions(expected['result'],actual['result'])
                if not result['passed'] or actual['result']['parameters']!=expected['result']['parameters']:
                    raise AssertionError(f'Incremental gate decisions differ at event {i}.')
                gates_checked+=1;full_exact+=actual['result']==expected['result']
                maximum_roundoff=max(maximum_roundoff,reproduction_difference(expected['result'],actual['result']))
        if delta['footprint']['retained_geometry_catalogs']!=1 or delta['footprint']['max_processing_geometry_catalogs']>2:
            raise AssertionError('Tracker retained more than its adjacent catalog window.')
        nodes_seen.extend(delta['nodes']);events_seen.extend(delta['tracking_events'])
        rel_seen.extend(delta['relationships']);stats_seen.extend(delta['group_statistics'])
    if nodes_seen!=graph['nodes'] or events_seen!=graph['events'] or rel_seen!=relationships or stats_seen!=rows:
        raise AssertionError('Concatenated incremental histories differ from the batch sequence.')
    final=json.loads((replay/'finish.json').read_text())
    if (final['segment_count']!=graph['segment_count'] or final['group_observations']!=len(rows)
            or final['tracking_event_count']!=len(graph['events']) or final['footprint']['retained_geometry_bytes']!=0
            or final['footprint']['retained_group_mapping_entries']!=0):
        raise AssertionError('Wrong final counters or working state not released.')
    with (replay/'footprint.csv').open() as stream:footprints=list(csv.DictReader(stream))
    if len(footprints)!=len(frames):raise AssertionError('Footprint schedule differs.')
    for i,row in enumerate(footprints):
        if int(row['event'])!=i or float(row['time'])!=frames[i]['time'] or int(row['retained_geometry_catalogs'])!=1:
            raise AssertionError('Footprint record disagrees with incremental output.')
    sources=[Path(__file__),Path('experiments/turbulence/animate_cadence_tracking.py'),Path('experiments/turbulence/match_periodic.py')]
    result=dict(passed=True,events=len(frames),periodic_partitions_match=partition_checks,
        graph_nodes_exact=len(nodes_seen),graph_relationships_exact=len(events_seen),group_statistic_rows_exact=len(stats_seen),
        shared_continuations=sum(r['inherited'] for r in stats_seen),
        shared_branches=sum(e['status']=='shared' and e['kind']!='continuation' for e in events_seen),
        gate_specific_relationships=sum(e['status']=='distance_specific' for e in events_seen),
        adjacent_gate_decisions_match=gates_checked,complete_matcher_records_exact=full_exact,
        matcher_reproduction_score_atol=1e-12,maximum_matcher_record_roundoff=maximum_roundoff,acceptance_rules_changed=False,
        segment_count=final['segment_count'],causal_availability_matches=True,reference_loaded_only_after_replay=True,
        max_retained_geometry_catalogs=report['max_retained_geometry_catalogs'],max_retained_geometry_bytes=report['max_retained_geometry_bytes'],
        max_processing_geometry_catalogs=report['max_processing_geometry_catalogs'],max_processing_geometry_bytes=report['max_processing_geometry_bytes'],
        final_retained_geometry_bytes=0,delayed_support_enabled=False,physical_identity_established=False,
        hydro_runner_connected=False,new_hydro_run=False,
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (replay/'replay.json',comparison/'comparison.json',comparison/'dense.json')},
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        scope='Independent one-event-at-a-time sparse replay agrees with checked batch geometry/history/statistics. Not in-simulation GPU validation, physical identity or runtime/memory benchmark.')
    (replay/'equivalence.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')},indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('comparison_dir',type=Path);parser.add_argument('replay_dir',type=Path)
    args=parser.parse_args();check(args.run_dir,args.comparison_dir,args.replay_dir)
