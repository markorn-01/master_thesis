"""Profile the unchanged host tracker on saved benchmark catalogs.

Catalog reads and correctness comparisons are outside the profile. A temporary
writer exercises the actual receive/close path, then its products must reproduce
the measured GPU run. These are local instrumented host times, not GPU workflow
timings or an attribution of the benchmark's added seconds.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import cProfile
from functools import wraps
import hashlib
import io
import json
from pathlib import Path
import platform
import pstats
import tempfile
import time
from unittest.mock import patch

import numpy as np

from experiments.turbulence.benchmark_tracking import check_consistency, compare_tracking, file_hash
from experiments.turbulence.tracking_products import PeriodicTrackingProducts


TOP_LEVEL = ('catalog_validation', 'spatial_grouping', 'two_gate_matching',
    'temporal_decisions', 'segment_assignment', 'group_statistics')


def measured(label, function, records, current_event):
    @wraps(function)
    def observe(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            records.append(dict(stage=label, event=current_event['index'], seconds=time.perf_counter()-start))
    return observe


def instrumentation(records, current_event):
    """Temporary namespace patches; restore originals even after an exception."""
    import experiments.turbulence.streaming_history as stream
    import experiments.astrolink.expanded_event_tracking as expanded
    import experiments.astrolink.event_tracking as events
    targets = [(stream, name, label) for name, label in (
        ('owned_periodic_catalog', 'catalog_validation'),
        ('connectivity_partition', 'spatial_grouping'),
        ('expanded_tracking', 'two_gate_matching'),
        ('interval_events', 'temporal_decisions'),
        ('assign_segments', 'segment_assignment'),
        ('event_rows', 'group_statistics'))]
    # These are nested within two_gate_matching, not additional exclusive time.
    targets.extend([(expanded, '_event_candidates', 'nested_support_and_candidates'),
        (events, 'select_events', 'nested_conflict_selection')])
    stack = ExitStack()
    try:
        for module, name, label in targets:
            stack.enter_context(patch.object(module, name, measured(label, getattr(module, name), records, current_event)))
    except BaseException:
        stack.close(); raise
    return stack


def profile(root, output):
    root, output = Path(root), Path(output)
    benchmark = json.loads((root/'benchmark.json').read_text())
    if benchmark['status'] != 'complete' or not benchmark['verification']['passed']:
        raise ValueError('Require a completed, accepted benchmark.')
    check_consistency(benchmark['modes'])
    for name, expected in benchmark['verification']['input_sha256'].items():
        if file_hash(root/name) != expected:
            raise ValueError('Benchmark input changed: '+name)
    for result in benchmark['modes'].values():
        for name, expected in result['source']['sha256'].items():
            if file_hash(name) != expected:
                raise ValueError('Recorded source differs from this checkout: '+name)
    source = root/'tracked/trial_00/products'
    count = benchmark['plan']['num_analysis']
    records, per_event = [], []
    current = dict(index=None); profiler = cProfile.Profile()
    with tempfile.TemporaryDirectory(prefix='periodic-tracking-profile-') as scratch:
        start = time.perf_counter()
        writer = PeriodicTrackingProducts(Path(scratch)/'tracking', catalog_input='saved_catalog_verification_replay')
        construction = time.perf_counter()-start
        succeeded = False
        try:
            with instrumentation(records, current):
                for index in range(count):
                    with np.load(source/f'surfaces_{index:04d}.npz', allow_pickle=False) as archive:
                        catalog = {key:archive[key].copy() for key in archive.files}
                    current['index'] = index
                    profiler.enable(); start = time.perf_counter()
                    try:
                        writer.receive(catalog)
                    finally:
                        duration = time.perf_counter()-start; profiler.disable()
                    per_event.append(dict(event=index, time=float(catalog['time']),
                        samples=len(catalog['positions']), receive_seconds=duration))
                profiler.enable(); start = time.perf_counter()
                try:
                    writer.close()
                finally:
                    closing = time.perf_counter()-start; profiler.disable()
            # Wrappers and profiler are no longer active during verification.
            maximum = compare_tracking(writer.directory, source/'tracking', count)
            succeeded = True
        finally:
            writer.close(success=succeeded)
    totals, calls = defaultdict(float), defaultdict(int)
    for row in records:
        totals[row['stage']] += row['seconds']; calls[row['stage']] += 1
    receiving = sum(row['receive_seconds'] for row in per_event)
    remainder = receiving-sum(totals[label] for label in TOP_LEVEL)
    if remainder < -1e-9:
        raise AssertionError('Stage accounting double-counted top-level time.')
    for event in per_event:
        for label in TOP_LEVEL:
            event[label+'_seconds'] = sum(r['seconds'] for r in records
                if r['event'] == event['event'] and r['stage'] == label)
        event['other_receive_seconds'] = event['receive_seconds']-sum(event[k+'_seconds'] for k in TOP_LEVEL)
    output.mkdir(parents=True, exist_ok=False)
    text = io.StringIO()
    pstats.Stats(profiler, stream=text).strip_dirs().sort_stats('cumulative').print_stats(40)
    (output/'cprofile.txt').write_text(text.getvalue())
    report = dict(profile_completed=True, profiled_events=count, sample_total=sum(e['samples'] for e in per_event),
        hostname=platform.node(), python=platform.python_version(), numpy=np.__version__,
        construction_seconds=construction, instrumented_receive_seconds=receiving, close_seconds=closing,
        top_level_stage_seconds={k:totals[k] for k in TOP_LEVEL},
        top_level_stage_calls={k:calls[k] for k in TOP_LEVEL},
        other_receive_seconds=max(0., remainder),
        other_receive_scope='Serialization/compression/file writes, metadata, tracker packaging and instrumentation overhead; not isolated I/O.',
        nested_matching_stage_seconds={k:totals[k] for k in ('nested_support_and_candidates', 'nested_conflict_selection')},
        nested_matching_stage_calls={k:calls[k] for k in ('nested_support_and_candidates', 'nested_conflict_selection')},
        reproduced_tracking_products=True, maximum_candidate_score_roundoff=maximum,
        matching_rules_changed=False, cprofile_enabled=True, temporary_tracking_outputs_preserved=False,
        per_event=per_event, benchmark_sha256=file_hash(root/'benchmark.json'),
        profile_source_sha256=file_hash(Path(__file__)),
        scope='Instrumented saved-catalog replay on this host. No hydro/GPU execution or catalog-read time. Same-model correctness, not a workflow speed measurement or direct allocation of GPU benchmark overhead.')
    (output/'profile.json').write_text(json.dumps(report, indent=2)+'\n')
    import csv
    with (output/'event_times.csv').open('w', newline='') as stream:
        table = csv.DictWriter(stream, fieldnames=list(per_event[0])); table.writeheader(); table.writerows(per_event)
    render(report, output/'host_stage_profile.png')
    print(json.dumps({k:v for k,v in report.items() if k != 'per_event'}, indent=2))
    return report


def render(report, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['Catalog validation', 'Spatial grouping', 'Two-gate matching',
        'Temporal decisions', 'Segment assignment', 'Group statistics', 'Other receive work']
    values = [report['top_level_stage_seconds'][k] for k in TOP_LEVEL]+[report['other_receive_seconds']]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(labels, values, color=['#89939f', '#568ab0', '#0d8391', '#89939f', '#89939f', '#89939f', '#ce7b42'])
    for bar, value in zip(bars, values):
        ax.text(value+.01*max(values), bar.get_y()+bar.get_height()/2,
            f'{value:.3f} s ({100*value/report["instrumented_receive_seconds"]:.1f}%)', va='center', fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0, max(values)*1.4); ax.set_xlabel('Instrumented host time (seconds)')
    ax.set_title(f'Saved-catalog host tracking profile | {report["profiled_events"]} events\n'
        'Same tracking products reproduced; these are not GPU workflow times')
    ax.grid(axis='x', alpha=.2)
    fig.text(.04, .035, 'cProfile and stage timers add overhead. Catalog reads are excluded. Other receive work includes packaging and file output.\n'
        'Nested support/candidate and conflict-selection times are already included in matching, not additional bars.', fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, 1)); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    profile(args.benchmark_dir, args.output_dir)
