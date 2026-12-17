"""Bounded adjacent-event periodic association on saved spatial partitions.

No persistent IDs, delayed support, hydro, sampling or threshold tuning. The
ordinary-distance comparison uses the SAME periodic spatial partitions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.astrolink.event_tracking import _event_candidates
from experiments.astrolink.expanded_event_tracking import expanded_tracking
from experiments.astrolink.surface_history import HistorySettings
from experiments.turbulence.animate_groups import load_group_frames


def event_key(event):
    return event['kind'],tuple(event['parents']),tuple(event['children'])


def accepted_keys(result):
    return {event_key(e) for e in result['events']}


def compare_decisions(base,actual):
    """Test boundary translation without relying on candidate-index identities."""
    a,b=base['candidates'],actual['candidates']
    candidates_equal=[event_key(e) for e in a]==[event_key(e) for e in b]
    costs=max((abs(x['score']-y['score']) for x,y in zip(a,b)),default=0.) if candidates_equal else None
    support_equal=candidates_equal and all(x['node_coverages']==y['node_coverages'] and
        x['exclusive_central_fractions']==y['exclusive_central_fractions'] for x,y in zip(a,b))
    ambiguous=lambda r:{event_key(r['candidates'][i]) for i in r['selection']['ambiguous']}
    decisions_equal=(accepted_keys(base)==accepted_keys(actual) and ambiguous(base)==ambiguous(actual)
                     and base['parents']==actual['parents'] and base['children']==actual['children'])
    return dict(passed=bool(candidates_equal and support_equal and decisions_equal and costs<=1e-12),
        candidate_kinds_and_groups_exact=candidates_equal,support_fractions_exact=bool(support_equal),
        accepted_ambiguous_and_unmatched_decisions_exact=decisions_equal,max_absolute_score_difference=costs,
        score_comparison_atol=1e-12,
        score_comparison_scope='Floating translation-check precision only; matcher score/tie/acceptance rules unchanged.')


def reference_support(pa,na,la,pb,nb,lb,gate,box,block=128):
    """All-pairs minimum-image support, independent of the search tree."""
    ia=np.flatnonzero(la>=0);ib=np.flatnonzero(lb>=0)
    na=np.asarray(na,dtype=float);nb=np.asarray(nb,dtype=float)
    na=na/np.linalg.norm(na,axis=1)[:,None];nb=nb/np.linalg.norm(nb,axis=1)[:,None]
    hits={}
    for start in range(0,len(ia),block):
        rows=ia[start:start+block]
        delta=pa[rows,None,:]-pb[None,ib,:]
        # Explicit minimum-image algebra, not the production helper/tree.
        delta-=box*np.floor(delta/box+.5)
        distances=np.sqrt(np.einsum('ijk,ijk->ij',delta,delta))
        normal_dot=np.einsum('ik,jk->ij',na[rows],nb[ib])
        left,right=np.nonzero((distances<=gate)&(normal_dot>=np.cos(np.deg2rad(60.))))
        for x,y in zip(left,right):
            i,j=int(rows[x]),int(ib[y]);key=(int(la[i]),int(lb[j]))
            parent,child=hits.setdefault(key,({},{}));distance=float(distances[x,y])
            parent[i]=min(parent.get(i,np.inf),distance);child[j]=min(child.get(j,np.inf),distance)
    return hits


def compare_support(actual,reference):
    keys_equal=actual.keys()==reference.keys();rows_equal=keys_equal;maximum=0.
    if keys_equal:
        for key in actual:
            for side in (0,1):
                a,b=actual[key][side],reference[key][side]
                rows_equal &= a.keys()==b.keys()
                for row in a.keys()&b.keys():maximum=max(maximum,abs(a[row]-b[row]))
    return dict(passed=bool(keys_equal and rows_equal and maximum<=1e-14),
        group_pair_keys_exact=keys_equal,covered_sample_rows_exact=bool(rows_equal),
        max_absolute_nearest_distance_difference=maximum,reference_distance_atol=1e-14)


def compact_summary(result):
    return dict(qualified_candidates=len(result['candidates']),accepted_events=len(result['events']),
        accepted_kinds={kind:sum(e['kind']==kind for e in result['events']) for kind in ('continuation','combination','separation')},
        ambiguous_candidates=len(result['selection']['ambiguous']),
        rejected_qualified_candidates=len(set(range(len(result['candidates'])))-set(result['selection']['accepted'])-set(result['selection']['ambiguous'])),
        unmatched_parents=sum(r['status']=='unmatched' for r in result['parents']),
        unmatched_children=sum(r['status']=='unmatched' for r in result['children']))


def match_sequence(root,groups,output):
    root,groups,output=Path(root),Path(groups),Path(output)
    events,group_report=load_group_frames(root,groups)
    for e in events:
        with np.load(e['surface_path'],allow_pickle=False) as c:e['normals']=c['normals'].astype(float)
    settings=HistorySettings(max_partners=5)
    shifts=np.array([[.5,0,0],[0,.5,0],[0,0,.5],[.25,.25,.25],[.125,.375,.625]])
    review_children=sorted(set([min(5,len(events)-1),len(events)//2,len(events)-1]))
    output.mkdir(parents=True,exist_ok=False)
    records=[];translations_checked=0;references_checked=0;changed_decision_children=set()
    for child in range(1,len(events)):
        a,b=events[child-1:child+1];box=a['box']
        args=[a['positions'],a['normals'],a['periodic_labels'],b['positions'],b['normals'],b['periodic_labels']]
        gates=[]
        for number,gate in enumerate(settings.association_gates):
            native=expanded_tracking(*args,gate,max_partners=5)
            periodic=expanded_tracking(*args,gate,max_partners=5,periodic_box=box)
            shift_checks=[];support_check=None
            decisions_changed=accepted_keys(native)!=accepted_keys(periodic)
            if decisions_changed:changed_decision_children.add(child)
            if child in review_children or decisions_changed:
                for shift in shifts:
                    shifted=expanded_tracking(np.mod(args[0]+shift*box,box),args[1],args[2],
                        np.mod(args[3]+shift*box,box),args[4],args[5],gate,max_partners=5,periodic_box=box)
                    shift_checks.append(dict(shift_box_fractions=shift.tolist(),**compare_decisions(periodic,shifted)))
                    translations_checked+=1
                actual_support=_event_candidates(*args,gate,periodic_box=box)[4]
                expected_support=reference_support(*args,gate,box)
                support_check=compare_support(actual_support,expected_support);references_checked+=1
            gates.append(dict(gate_index=number,gate_physical=gate,gate_reference_cells=gate*64,
                gate_native_cells=gate/float(a['dx']),native=native,periodic=periodic,
                native_summary=compact_summary(native),periodic_summary=compact_summary(periodic),
                translations=shift_checks,independent_point_support=support_check,
                passed=all(r['passed'] for r in shift_checks) and (support_check is None or support_check['passed'])))
            print(f"interval {child-1}->{child}, gate={gate:.5f}: accepted {len(native['events'])}->{len(periodic['events'])}; checks={gates[-1]['passed']}",flush=True)
        shared={mode:sorted(accepted_keys(gates[0][mode])&accepted_keys(gates[1][mode])) for mode in ('native','periodic')}
        record=dict(parent_event=child-1,child_event=child,parent_time=a['time'],child_time=b['time'],
            parent_samples=len(args[0]),child_samples=len(args[3]),gates=gates,shared_events=shared,
            shared_meaning='Accepted at both fixed distance gates, not independent physical truth.',
            passed=all(g['passed'] for g in gates))
        (output/f'interval_{child:04d}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        records.append(dict(parent_event=child-1,child_event=child,parent_time=a['time'],child_time=b['time'],
            passed=record['passed'],shared_native_events=len(shared['native']),shared_periodic_events=len(shared['periodic']),
            gates=[dict(gate_physical=g['gate_physical'],native=g['native_summary'],periodic=g['periodic_summary']) for g in gates]))
    inputs=dict(group_report['input_sha256'])
    inputs[str(groups/'verification.json')]=hashlib.sha256((groups/'verification.json').read_bytes()).hexdigest()
    for p in groups.glob('periodic_groups_*.npz'):inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    sources=[Path(__file__),Path('experiments/astrolink/event_tracking.py'),Path('experiments/astrolink/expanded_event_tracking.py'),
        Path('experiments/astrolink/periodic_geometry.py'),Path('experiments/astrolink/surface_history.py'),
        Path('experiments/turbulence/animate_groups.py'),Path('experiments/turbulence/animate_spatial.py')]
    report=dict(passed=all(r['passed'] for r in records),events=len(events),adjacent_intervals=len(records),
        matcher='existing maximum-five adjacent-event candidate/optimization model',
        spatial_partitions='same validated periodic partitions for both temporal-distance modes',
        gates_physical=list(settings.association_gates),gates_reference_cells=[g*64 for g in settings.association_gates],
        gates_native_cells=[g/float(events[0]['dx']) for g in settings.association_gates],
        acceptance=dict(coverage=.5,exclusive_fraction=.1,distance_weight=.25,normal_angle=60.,max_partners=5,tie_tolerance=1e-8),
        review_child_events=sorted(set(review_children)|changed_decision_children),
        requested_review_child_events=review_children,changed_decision_child_events=sorted(changed_decision_children),
        translation_checks=translations_checked,
        independent_support_checks=references_checked,intervals=records,
        input_sha256=inputs,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        interval_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('interval_*.json')},
        persistent_segment_ids_assigned=False,delayed_support_enabled=False,physical_ancestry_established=False,
        scope='Offline adjacent geometric associations on saved samples, with explicit ambiguity and gate sensitivity. No new hydro, online tracker, delayed motion model, periodic mesh or energy validation.')
    (output/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if not report['passed']:raise AssertionError('Periodic matching checks failed; inspect interval reports.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('groups_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();match_sequence(args.run_dir,args.groups_dir,args.output_dir)
