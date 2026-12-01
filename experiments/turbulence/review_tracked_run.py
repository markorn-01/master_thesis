"""Read back an online periodic tracking run without evolving the gas.

Reproduce the emitted incremental records from the saved catalogs, check the
copied fingerprints and primary products, and plot the recorded histories.
This verifies reproducibility, not independent physical shock identities.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_cadence_tracking import evidence_path
from experiments.turbulence.animate_segment_history import segment_color
from experiments.turbulence.audit_pilot_comparison import compare_saved
from experiments.turbulence.check_periodic_streaming import reproduction_difference
from experiments.turbulence.group_periodic import sorted_edges
from experiments.turbulence.review_evolution import load_evolution
from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory
from experiments.turbulence.tracking_products import GROUP_FIELDS, load_delta


def review(root):
    root = Path(root)
    metadata = json.loads((root/'metadata.json').read_text())
    recorded = json.loads((root/'equivalence.json').read_text())
    tracking = json.loads((root/'tracking_equivalence.json').read_text())
    if not (recorded['passed'] and tracking['passed'] and metadata.get('group_tracking_enabled')):
        raise ValueError('Require a completed, accepted tracked run.')
    fingerprints = {}
    for mapping in (metadata['source_sha256'], tracking['source_sha256'], tracking['input_sha256']):
        for name, expected in mapping.items():
            path = evidence_path(name)
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError('Recorded evidence differs: '+str(path))
            fingerprints[str(path)] = actual
    primary = compare_saved(root)
    if not primary['summary']['saved_products_pass_strict_policy']:
        raise AssertionError('Copied primary products fail comparison.')
    flow, shocks, health = load_evolution(root)
    stream = PeriodicStreamingShockHistory()
    rows, relationships, accounting = [], [], []
    exact = 0
    maximum_roundoff = 0.
    for index, time in enumerate(flow['time']):
        path = root/'online'/f'surfaces_{index:04d}.npz'
        with np.load(path, allow_pickle=False) as archive:
            catalog = {key:archive[key].copy() for key in archive.files}
        delta = stream.push(catalog)
        partition = delta.pop('partition')
        saved = load_delta(root/'online/tracking', index)
        if delta['time'] != time:
            raise AssertionError('Tracking and flow event times differ.')
        # Decisions, statistics and identities remain exact. Only continuous
        # candidate scores may differ by the existing reproduction tolerance.
        for key in delta.keys()-{'adjacent_records'}:
            if delta[key] != saved[key]:
                raise AssertionError(f'Online/replay {key} differs at event {index}.')
        maximum_roundoff = max(maximum_roundoff,
            reproduction_difference(delta['adjacent_records'], saved['adjacent_records']))
        exact += delta == saved
        with np.load(root/'online/tracking'/f'partition_{index:04d}.npz', allow_pickle=False) as archive:
            if set(archive.files) != set(partition)|{'time'} or float(archive['time']) != time:
                raise AssertionError('Invalid saved partition schema or time.')
            for key, value in partition.items():
                a, b = (sorted_edges(value), sorted_edges(archive[key])) if key == 'edges' else (value, archive[key])
                if not np.array_equal(a, b):
                    raise AssertionError(f'Saved partition {key} differs at event {index}.')
        rows.extend(saved['group_statistics'])
        relationships.extend(saved['relationships'])
        accounting.append(saved['accounting'])
    final = stream.finish()
    if final != json.loads((root/'online/tracking/finish.json').read_text()):
        raise AssertionError('Final tracking counters differ.')
    with (root/'online/tracking/group_history.csv').open() as file:
        expected = [{key:'' if row[key] is None else str(row[key]) for key in GROUP_FIELDS} for row in rows]
        if list(csv.DictReader(file)) != expected:
            raise AssertionError('Group history differs from event records.')
    segments = defaultdict(list)
    for row in rows:
        segments[row['segment_id']].append(row)
    longest = max(segments.values(), key=lambda rs:rs[-1]['time']-rs[0]['time'], default=[])
    kinds = Counter(r['status']+':'+r['kind'] for r in relationships)
    summary = dict(review_passed=True, num_cells=metadata['num_cells'], events=len(flow['time']),
        primary_fields_checked=len(primary['comparisons']),
        primary_fields_exact=sum(r['exact'] for r in primary['comparisons']),
        local_tracking_records_exact=exact,
        local_tracking_decisions_and_statistics_exact=True,
        local_candidate_score_max_absolute_difference=maximum_roundoff,
        reproduction_score_atol=1e-12,
        group_observations=len(rows), segments=len(segments),
        single_observation_segments=sum(len(rs)==1 for rs in segments.values()),
        segments_with_continuation=sum(len(rs)>1 for rs in segments.values()),
        relationship_counts=dict(kinds),
        longest_segment=None if not longest else dict(label=longest[0]['segment_label'],
            observations=len(longest), start=longest[0]['time'], end=longest[-1]['time']),
        final_accounting=accounting[-1], mass_max_relative_error=health['mass_max_relative_error'],
        checked_fingerprints=len(fingerprints), input_sha256=fingerprints,
        recorded_final_state_exact=recorded['final_gas_state_exact'],
        final_state_independently_rechecked=False,
        scope='Saved-product, provenance and incremental-model reproduction only. Final gas arrays are not retained for local rechecking; no physical-identity, completeness, stationarity or cost validation.')
    for path in (root/'equivalence.json', root/'checks.json', root/'metadata.json',
                 root/'tracking_equivalence.json', root/'online/tracking/group_history.csv',
                 root/'online/tracking/finish.json'):
        summary['input_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary['review_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return flow, shocks, rows, accounting, segments, summary


def render(flow, shocks, rows, accounting, segments, summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    time = flow['time']
    ax = axes[0, 0]
    ax.plot(time, shocks['surface_cells_all'], label='All detected')
    ax.plot(time, [r['retained_samples'] for r in accounting], '--', label='In retained groups')
    ax.set(title='Detected surface samples', ylabel='Cell-sample count'); ax.legend()
    ax = axes[0, 1]
    ax.step(time, [r['retained_groups'] for r in accounting], where='mid')
    ax.set(title='Groups at each event', ylabel='Current group count')
    ax = axes[1, 0]
    for segment, observations in segments.items():
        x = [r['time'] for r in observations]
        ax.plot(x, [segment]*len(x), '-o', color=segment_color(segment), ms=3, lw=2)
    ax.set(title='Accepted segment lifetimes | one dot = one observation', ylabel='Segment ID (T label)')
    ax = axes[1, 1]
    for segment, observations in segments.items():
        x = [r['time'] for r in observations]
        y = [np.nan if r['median_mach'] is None else r['median_mach'] for r in observations]
        ax.plot(x, y, '-o', color=segment_color(segment), ms=3, lw=1.5)
    ax.set(title='Median shock Mach in each group', ylabel='Sample-count-weighted Mach')
    for ax in axes.flat:
        ax.set_xlim(time[0], time[-1]); ax.set_xlabel('Actual simulation time (code units)'); ax.grid(alpha=.22)
    fig.suptitle(f"Online periodic turbulence tracking | {summary['num_cells']}³ | {summary['events']} events\n"
        f"{summary['group_observations']} group observations, {summary['segments']} segments, "
        f"{summary['single_observation_segments']} single-observation segments", fontsize=14)
    fig.text(.07, .025, 'Colors link lifetime and Mach panels (palette repeats). Lines connect accepted one-to-one continuations only.\n'
        'Combinations start new IDs; unmatched fragments remain separate. Geometric segments are not established physical shock identities.', fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .91)); fig.savefig(path, dpi=160); plt.close(fig)


def run(args):
    flow, shocks, rows, accounting, segments, summary = review(args.run_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    render(flow, shocks, rows, accounting, segments, summary, args.output_dir/'tracking_overview.png')
    (args.output_dir/'local_review.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in summary.items() if key not in ('input_sha256','review_source_sha256')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    run(parser.parse_args())
