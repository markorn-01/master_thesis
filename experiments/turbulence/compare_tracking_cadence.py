"""Compare fine and decimated tracking on ONE saved periodic hydro trajectory.

No second hydro realization, changed distance gates or forced identity links.
The primary comparison uses group pairs at identical endpoint observations.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.astrolink.expanded_event_tracking import expanded_tracking
from experiments.astrolink.surface_history import HistorySettings
from experiments.turbulence.animate_groups import load_group_frames
from experiments.turbulence.build_segment_history import checked_graph
from experiments.turbulence.group_periodic import group_sequence
from experiments.turbulence.match_periodic import accepted_keys, compact_summary


def cadence_plan():
    """Frozen experiment specification; no inference from the older trajectory."""
    settings = HistorySettings(max_partners=5)
    return dict(num_cells=32, num_analysis=81, t_end=.50, initial_pressure=.50,
        cfl=.4, seed=42, driving_velocity=2., mhd=False, winds=False,
        periodic_analysis=True, dense_interval=.00625, coarse_stride=4,
        coarse_events=21, coarse_interval=.025,
        gates_physical=list(settings.association_gates),
        grouping=dict(radius_cells=settings.grouping_radius_cells,
                      max_angle_degrees=settings.normal_angle, min_display_size=settings.min_group_samples),
        same_trajectory_required=True, coarse_simulation_run=False,
        verification_snapshot_array_bytes=81*5*32**3*4,
        scope='Cadence sensitivity of geometric continuation, not physical identity, convergence or performance validation.')


def cadence_indices(times, stride):
    times = np.asarray(times, dtype=float)
    if (type(stride) is not int or stride < 2 or times.ndim != 1 or len(times) <= stride
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or (len(times)-1) % stride):
        raise ValueError('Require increasing finite times and integer stride >=2 dividing all intervals.')
    dt = np.diff(times)
    if not np.allclose(dt, dt[0], rtol=1e-5, atol=1e-7):
        raise ValueError('This bounded comparison requires a uniform saved cadence.')
    return list(range(len(times))), list(range(0, len(times), stride))


def match_selected(frames, indices):
    """Reuse spatial partitions and the frozen matcher for selected observations."""
    if (not indices or sorted(set(indices)) != list(indices)
            or indices[0] != 0 or indices[-1] != len(frames)-1):
        raise ValueError('Select increasing unique events including both endpoints.')
    settings = HistorySettings(max_partners=5)
    comparisons = []; intervals = []
    for local in range(1, len(indices)):
        left, right = indices[local-1:local+1]
        a, b = frames[left], frames[right]
        if not np.array_equal(a['box'], b['box']) or a['dx'] != b['dx']:
            raise ValueError('Cadence comparison requires a fixed periodic grid.')
        args = (a['positions'], a['normals'], a['periodic_labels'],
                b['positions'], b['normals'], b['periodic_labels'])
        gates = []
        for gate in settings.association_gates:
            result = expanded_tracking(*args, gate, max_partners=5, periodic_box=a['box'])
            comparisons.append(dict(parent_event=local-1, child_event=local,
                gate_reference_cells=gate*64, result=result))
            gates.append(dict(gate_physical=gate, result=result, summary=compact_summary(result)))
        shared = accepted_keys(gates[0]['result']) & accepted_keys(gates[1]['result'])
        union = accepted_keys(gates[0]['result']) | accepted_keys(gates[1]['result'])
        intervals.append(dict(parent_local_event=local-1, child_local_event=local,
            parent_source_event=left, child_source_event=right,
            parent_time=a['time'], child_time=b['time'], gates=gates,
            shared_continuations=sum(key[0] == 'continuation' for key in shared),
            shared_branches=sum(key[0] != 'continuation' for key in shared),
            gate_specific_relationships=len(union-shared)))
    groups = [sorted(map(int, np.unique(frames[i]['periodic_labels'][frames[i]['periodic_labels'] >= 0]))) for i in indices]
    graph = checked_graph(groups, [frames[i]['time'] for i in indices], comparisons)
    by_segment = {}
    for node in graph['nodes']:
        by_segment.setdefault(node['segment_id'], []).append(node)
    durations = [nodes[-1]['time']-nodes[0]['time'] for nodes in by_segment.values() if len(nodes) > 1]
    children = sum(n['event'] > 0 for n in graph['nodes'])
    inherited = sum(n['inherited'] for n in graph['nodes'])
    summary = dict(events=len(indices), intervals=len(indices)-1, group_observations=len(graph['nodes']),
        child_group_observations=children, inherited_child_observations=inherited,
        inherited_child_fraction=inherited/children if children else None,
        fraction_scope='Descriptive; denominators differ by cadence. Common-endpoint comparison is primary.',
        segments=graph['segment_count'], segments_with_continuation=len(durations),
        single_observation_segments=len(by_segment)-len(durations),
        longest_accepted_duration=max(durations, default=0.),
        median_continued_segment_duration=float(np.median(durations)) if durations else None,
        shared_branches=sum(r['shared_branches'] for r in intervals),
        gate_specific_relationships=sum(r['gate_specific_relationships'] for r in intervals),
        ambiguous_candidates_by_gate=[sum(len(r['gates'][g]['result']['selection']['ambiguous']) for r in intervals) for g in (0, 1)])
    return dict(source_events=list(indices), graph=graph, intervals=intervals, summary=summary)


def common_endpoints(dense, coarse, frames):
    """Compare uninterrupted continuation chains at the SAME group observations."""
    dense_lookup = {(dense['source_events'][n['event']], n['group']):n for n in dense['graph']['nodes']}
    coarse_lookup = {(coarse['source_events'][n['event']], n['group']):n for n in coarse['graph']['nodes']}
    rows = []
    for left, right in zip(coarse['source_events'], coarse['source_events'][1:]):
        a = {g:n for (i, g), n in dense_lookup.items() if i == left}
        b = {g:n for (i, g), n in dense_lookup.items() if i == right}
        if (set(a) != {g for (i, g) in coarse_lookup if i == left}
                or set(b) != {g for (i, g) in coarse_lookup if i == right}):
            raise AssertionError('The two cadences must share identical endpoint group observations.')
        fine = {(p, c) for p in a for c in b if a[p]['segment_id'] == b[c]['segment_id']}
        direct = {(p, c) for p in a for c in b if
            coarse_lookup[left, p]['segment_id'] == coarse_lookup[right, c]['segment_id']}
        # A fine chain's ID can survive only across all intermediate accepted links.
        row = dict(parent_source_event=left, child_source_event=right,
            parent_time=frames[left]['time'], child_time=frames[right]['time'],
            parent_groups=len(a), child_groups=len(b),
            dense_chain_pairs=sorted(fine), coarse_direct_pairs=sorted(direct),
            common_pairs=sorted(fine & direct), dense_only_pairs=sorted(fine-direct),
            coarse_only_pairs=sorted(direct-fine),
            groups_and_sample_memberships_shared=True,
            interpretation='Continuity decisions, not independently known physical ancestry.')
        rows.append(row)
    return rows


def summarize_endpoints(rows):
    dense = sum(len(r['dense_chain_pairs']) for r in rows)
    coarse = sum(len(r['coarse_direct_pairs']) for r in rows)
    gains = sum(len(r['dense_only_pairs']) for r in rows)
    losses = sum(len(r['coarse_only_pairs']) for r in rows)
    children = sum(r['child_groups'] for r in rows)
    return dict(common_intervals=len(rows), common_child_group_observations=children,
        dense_chain_connections=dense, coarse_direct_connections=coarse,
        same_connections=sum(len(r['common_pairs']) for r in rows),
        dense_only_connections=gains, coarse_only_connections=losses,
        dense_common_child_fraction=dense/children if children else None,
        coarse_common_child_fraction=coarse/children if children else None,
        finding=('more_common_endpoint_continuations_with_dense_sampling' if dense > coarse else
                 'fewer_common_endpoint_continuations_with_dense_sampling' if dense < coarse else
                 'same_connections_at_common_endpoints' if not gains and not losses else
                 'same_count_but_different_common_endpoint_connections'),
        limitation='More geometric connections alone do not prove more accurate physical shock identities.')


def render_comparison(dense, coarse, endpoints, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    end = summarize_endpoints(endpoints)
    x = [r['child_time'] for r in endpoints]
    axes[0].plot(x, [len(r['dense_chain_pairs']) for r in endpoints], '-o', label='All events: uninterrupted chain')
    axes[0].plot(x, [len(r['coarse_direct_pairs']) for r in endpoints], '--s', label='Every fourth event: direct link' if len(dense['source_events']) == 4*(len(coarse['source_events'])-1)+1 else 'Decimated events: direct link')
    axes[0].set(title='Primary comparison: identical group observations at shared endpoint times',
                xlabel='Child endpoint simulation time', ylabel='Continuation connections')
    axes[0].legend(fontsize=9)
    axes[0].set_ylim(0, max(1, max((len(r[key]) for r in endpoints
        for key in ('dense_chain_pairs', 'coarse_direct_pairs')), default=0))*1.15)
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    colors = ('#087f8c', '#d9751f')
    for result, color, label, ax in ((dense, colors[0], 'All saved events', axes[1]),
                                    (coarse, colors[1], 'Decimated events', axes[2])):
        for segment in sorted({n['segment_id'] for n in result['graph']['nodes']}):
            nodes = [n for n in result['graph']['nodes'] if n['segment_id'] == segment]
            ax.plot([n['time'] for n in nodes], np.full(len(nodes), segment), '-o', color=color, ms=3, lw=1.5)
        s = result['summary']
        ax.set(title=f"{label}: {s['events']} observations; longest accepted span {s['longest_accepted_duration']:.4f}",
               xlabel='Actual simulation time', ylabel='Segment ID within this cadence')
    for ax in axes:
        ax.grid(alpha=.22)
        ax.set_xlim(endpoints[0]['parent_time'], endpoints[-1]['child_time'])
    fig.suptitle('Tracking cadence sensitivity | one hydro trajectory, frozen partitions and gates', fontsize=14)
    fig.text(.09, .022,
        f"Shared-endpoint connections: dense {end['dense_chain_connections']}, coarse {end['coarse_direct_connections']}; "
        f"dense-only {end['dense_only_connections']}, coarse-only {end['coarse_only_connections']}.\n"
        'Segment labels differ between cadences. Single points are observations, not proven births/deaths. No physical-identity validation.', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(path, dpi=150);plt.close(fig)


def compare(root, output, *, stride=4, groups_dir=None):
    root, output = Path(root), Path(output)
    metadata = json.loads((root/'metadata.json').read_text())
    equivalence = json.loads((root/'equivalence.json').read_text())
    if not equivalence.get('passed'):
        raise ValueError('Require a completed run with passing online/offline verification.')
    # Validate selection before creating any output directories.
    cadence_indices(metadata['actual_times'], stride)
    output.mkdir(parents=True, exist_ok=False)
    if groups_dir is None:
        groups_dir = output/'groups'
        group_sequence(root, groups_dir)
    frames, group_report = load_group_frames(root, groups_dir)
    if group_report['settings'] != cadence_plan()['grouping']:
        raise ValueError('Require the frozen spatial grouping settings for this cadence comparison.')
    dense_indices, coarse_indices = cadence_indices([f['time'] for f in frames], stride)
    for frame in frames:
        with np.load(frame['surface_path'], allow_pickle=False) as archive:
            frame['normals'] = archive['normals'].astype(float)
    dense = match_selected(frames, dense_indices)
    coarse = match_selected(frames, coarse_indices)
    endpoints = common_endpoints(dense, coarse, frames)
    for name, value in (('dense', dense), ('coarse', coarse), ('common_endpoints', endpoints)):
        (output/(name+'.json')).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    with (output/'common_endpoints.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['parent_source_event', 'child_source_event', 'parent_time',
            'child_time', 'parent_groups', 'child_groups', 'dense_chain_connections', 'coarse_direct_connections',
            'same_connections', 'dense_only_connections', 'coarse_only_connections'])
        writer.writeheader()
        for row in endpoints:
            writer.writerow({**{k:row[k] for k in ('parent_source_event', 'child_source_event', 'parent_time',
                'child_time', 'parent_groups', 'child_groups')},
                **{name:len(row[key]) for name, key in (('dense_chain_connections', 'dense_chain_pairs'),
                    ('coarse_direct_connections', 'coarse_direct_pairs'), ('same_connections', 'common_pairs'),
                    ('dense_only_connections', 'dense_only_pairs'), ('coarse_only_connections', 'coarse_only_pairs'))}})
    render_comparison(dense, coarse, endpoints, output/'cadence_comparison.png')
    inputs = dict(group_report['input_sha256'])
    for p in (root/'equivalence.json', Path(groups_dir)/'verification.json'):
        inputs[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    for p in Path(groups_dir).glob('periodic_groups_*.npz'):
        inputs[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [Path(__file__), Path('experiments/astrolink/event_tracking.py'),
        Path('experiments/astrolink/expanded_event_tracking.py'), Path('experiments/astrolink/periodic_geometry.py'),
        Path('experiments/astrolink/event_history.py'), Path('experiments/astrolink/continuation_segments.py'),
        Path('experiments/astrolink/surface_history.py'), Path('experiments/turbulence/animate_groups.py'),
        Path('experiments/turbulence/build_segment_history.py'), Path('experiments/turbulence/match_periodic.py'),
        Path('experiments/turbulence/group_periodic.py'), Path('experiments/astrolink/shock_connectivity.py')]
    summary = dict(comparison_completed=True, same_trajectory=True, same_endpoint_partitions=True,
        second_hydro_run=False, coarse_stride=stride, num_cells=metadata['num_cells'],
        initial_pressure=metadata['initial_pressure'], seed=metadata['seed'],
        time_start=frames[0]['time'], time_end=frames[-1]['time'],
        dense_interval=float(np.median(np.diff([f['time'] for f in frames]))),
        coarse_interval=float(np.median(np.diff([frames[i]['time'] for i in coarse_indices]))),
        dense=dense['summary'], coarse=coarse['summary'], common_endpoints=summarize_endpoints(endpoints),
        gates_physical=list(HistorySettings().association_gates), thresholds_changed=False,
        physical_identity_established=False,
        proposed_81_event_experiment=bool(len(frames) == 81 and stride == 4 and metadata['num_cells'] == 32
            and np.isclose(metadata['initial_pressure'], .5) and metadata['seed'] == 42
            and np.isclose(metadata['cfl'], .4) and np.isclose(metadata['driving_velocity'], 2.)
            and np.isclose(frames[0]['time'], 0) and np.isclose(frames[-1]['time'], .5)),
        input_sha256=inputs, source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
        scope='Geometric cadence sensitivity on one saved realization; not full trajectory equivalence to the older 21-event run, physical accuracy, convergence, stationarity or cost validation.')
    (output/'comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:summary[k] for k in ('comparison_completed', 'proposed_81_event_experiment',
        'dense_interval', 'coarse_interval', 'common_endpoints')}, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, nargs='?')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--groups-dir', type=Path)
    parser.add_argument('--coarse-stride', type=int, default=4)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only:
        print(json.dumps(cadence_plan(), indent=2))
    elif args.run_dir is None or args.output_dir is None:
        parser.error('Supply run_dir and --output-dir for saved-data comparison.')
    else:
        compare(args.run_dir, args.output_dir, stride=args.coarse_stride, groups_dir=args.groups_dir)
