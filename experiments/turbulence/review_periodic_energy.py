"""Integrate checked periodic group power on accepted continuation segments.

Saved-data review only: reproduce the power reduction, compare online/offline
scalar accumulation, and independently check the saved energy arithmetic.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_segment_history import segment_color
from experiments.turbulence.periodic_group_energy import POLICY, PeriodicEnergyAccumulator, check_energy_sequence
from experiments.turbulence.periodic_group_power import group_measurements
from experiments.turbulence.review_periodic_power import compare_measurements, load_catalog
from experiments.turbulence.review_wind_pilot import review
from experiments.turbulence.tracking_products import load_delta


def segment_summaries(sequence):
    groups = {}
    for rows in sequence:
        for row in rows:
            if row['segment_id'] is not None:
                groups.setdefault(row['segment_id'], []).append(row)
    result = []
    for segment, rows in sorted(groups.items()):
        first, last = rows[0], rows[-1]
        result.append(dict(segment_id=segment, first_event=first['event'], last_event=last['event'],
            first_time=first['time'], last_time=last['time'], observations=len(rows),
            present_at_final_event=last['event'] == len(sequence)-1,
            start_reason=first['transition'], parent_segments=first['accepted_parent_segments'],
            parent_strict_energies=first['accepted_parent_energies'],
            parent_usable_surface_energies=first['accepted_parent_usable_surface_energies'],
            usable_intervals=sum(r['usable_surface_interval_valid'] for r in rows),
            strict_intervals=sum(r['interval_valid'] for r in rows),
            accumulated_measured_dissipated_energy=last['cumulative_usable_surface_energy'],
            strict_accumulated_measured_energy=last['cumulative_measured_energy'],
            observed_duration=last['segment_observed_duration'],
            included_duration=last['usable_surface_covered_duration'], strict_included_duration=last['covered_duration'],
            included_time_fraction=last['usable_surface_time_fraction'], strict_time_fraction=last['strict_time_fraction'],
            usable_area_time_fraction=last['usable_surface_area_time_fraction']))
    return result


def energy_links(rows, *, strict=False):
    """Return only included adjacent intervals, never visually bridge a gap."""
    key = 'interval_valid' if strict else 'usable_surface_interval_valid'
    energy = 'cumulative_measured_energy' if strict else 'cumulative_usable_surface_energy'
    links = []
    for previous, current in zip(rows, rows[1:]):
        if current[key]:
            if (previous['event']+1 != current['event']
                    or previous['segment_id'] != current['segment_id']
                    or previous[energy] is None or current[energy] is None):
                raise ValueError('Energy link is not a measured adjacent segment interval.')
            links.append(([previous['time'], current['time']], [previous[energy], current[energy]]))
    return links


def make_figure(sequence, metadata, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = [r for event in sequence for r in event if r['segment_id'] is not None]
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    for segment in sorted({r['segment_id'] for r in rows}):
        selected = [r for r in rows if r['segment_id'] == segment]
        color = segment_color(segment)
        times = [r['time'] for r in selected]
        values = [np.nan if r['measured_power'] is None else r['measured_power'] for r in selected]
        axes[0].plot(times, values, '-', color=color, lw=1.2)
        for full in (True, False):
            points = [r for r in selected if r['measured_power'] is not None and r['fully_usable'] == full]
            axes[0].scatter([r['time'] for r in points], [r['measured_power'] for r in points], s=15,
                            facecolors=[color] if full else 'none', edgecolors=[color])
        for strict, style, marker, value_key, available_key in (
                (False, '-', 'o', 'cumulative_usable_surface_energy', 'usable_surface_measurement_available'),
                (True, '--', 'x', 'cumulative_measured_energy', 'integration_eligible')):
            for x, y in energy_links(selected, strict=strict):
                axes[1].plot(x, y, style, color=color, lw=1.5 if not strict else 1.)
            points = [r for r in selected if r[available_key] and r[value_key] is not None]
            axes[1].plot([r['time'] for r in points], [r[value_key] for r in points], marker,
                         color=color, ms=3, linestyle='none')
            key = 'strict_time_fraction' if strict else 'usable_surface_time_fraction'
            axes[2].plot(times, [np.nan if r[key] is None else 100*r[key] for r in selected],
                         style, color=color, lw=1.1)
        if selected[-1]['event'] == len(sequence)-1:
            last = selected[-1]
            for ax, key in ((axes[0], 'measured_power'), (axes[1], 'cumulative_usable_surface_energy')):
                if last[key] is not None:
                    ax.annotate(f'T{segment:02d}', (times[-1], last[key]), xytext=(-3, 6),
                                textcoords='offset points', ha='right', color=color, fontsize=9)
    axes[0].set(title='Instantaneous group power | filled points: fully usable; open: partial',
                ylabel='Measured dissipated power')
    axes[1].set(title='Accumulated measured dissipated energy | gaps: excluded intervals', ylabel='Measured energy')
    axes[1].margins(y=.10)
    axes[1].legend(handles=[Line2D([], [], color='0.25', marker='o', label='Usable surface'),
                            Line2D([], [], color='0.5', ls='--', marker='x', label='Strict endpoint quality')],
                   loc='upper left', fontsize=9)
    axes[2].set(title='Included duration / observed segment duration | undefined at first observation',
                ylabel='Time coverage (%)', xlabel='Actual simulation time', ylim=(-3, 103))
    for ax in axes:
        ax.axvline(metadata['wind_start'], ls=':', c='#c65d00', lw=1.2)
        ax.set_xlim(metadata['actual_times'][0], metadata['actual_times'][-1]); ax.grid(alpha=.22)
    fig.suptitle(f"Periodic segment energy | {metadata['num_cells']}³ wind/turbulence pilot | source enabled at t={metadata['wind_start']:g}", fontsize=15)
    fig.text(.07, .023, 'Same T colors as the geometry views; colors can repeat. T35 predates wind activation: this is not wind-only heating.\n'
             'Only shared adjacent continuations carry energy. Branch children start fresh; parent ledgers stay separate. Ungrouped power has no integral.\n'
             'Usable measured subsets can change with time; no missing-area correction, material-patch identity, complete-shock or gas-energy-budget claim.', fontsize=9)
    fig.tight_layout(rect=(0, .085, 1, .95)); fig.savefig(path, dpi=160); plt.close(fig)


def run(args):
    root, power_dir, output = Path(args.run_dir), Path(args.power_dir), Path(args.output_dir)
    data = review(root)
    power_report = json.loads((power_dir/'verification.json').read_text())
    if not power_report['passed'] or power_report['events'] != len(data['metadata']['actual_times']):
        raise ValueError('Require accepted power reduction for this schedule.')
    fingerprints = {**data['summary']['input_sha256'], **power_report['input_sha256'], **power_report['source_sha256']}
    for name, sha in fingerprints.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != sha:
            raise ValueError('Power input/source changed: '+name)
    saved = json.loads((power_dir/'group_power_history.json').read_text())
    accumulators = [PeriodicEnergyAccumulator(), PeriodicEnergyAccumulator()]
    sequence = []; deltas = []; reproduced_power = []
    for event, time in enumerate(data['metadata']['actual_times']):
        delta = load_delta(root/'online/tracking', event)
        other_delta = load_delta(root/'offline_tracking_reference', event)
        online_rows = None
        for side, (directory, tracking, change) in enumerate((
                ('online', 'online/tracking', delta),
                ('offline_reference', 'offline_tracking_reference', other_delta))):
            path = root/directory/f'surfaces_{event:04d}.npz'
            partition_path = root/tracking/f'partition_{event:04d}.npz'
            with np.load(partition_path, allow_pickle=False) as archive:
                labels = archive['labels'].copy()
            measured = group_measurements(load_catalog(path), labels, change['nodes'])
            for row in measured:
                row.update(event=event, time=float(time))
            if side == 0:
                compare_measurements(measured, [r for r in saved if r['event'] == event], exact=True)
                reproduced_power.extend(measured)
                online_rows = accumulators[side].push(measured, change)
            else:
                reference_rows = accumulators[side].push(measured, change)
                compare_measurements(online_rows, reference_rows, exact=True)
            for p in (path, partition_path, root/tracking/f'event_{event:04d}.json.gz'):
                fingerprints[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        sequence.append(online_rows); deltas.append(delta)
    compare_measurements(reproduced_power, saved, exact=True)
    batch = check_energy_sequence(sequence, deltas)
    ledgers = segment_summaries(sequence)
    output.mkdir(parents=True, exist_ok=False)
    flat = [row for event in sequence for row in event]
    for name, records in (('group_energy_history', flat), ('segment_energy_summary', ledgers)):
        (output/(name+'.json')).write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
        with (output/(name+'.csv')).open('x', newline='') as stream:
            if records:
                writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    make_figure(sequence, data['metadata'], output/'periodic_group_energy.png')
    for p in (power_dir/'verification.json', power_dir/'group_power_history.json'):
        fingerprints[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name, sha in fingerprints.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != sha:
            raise ValueError('Energy input changed during review: '+name)
    report = dict(passed=True, events=len(sequence), retained_group_observations=sum(r['segment_id'] is not None for r in flat),
        segments=len(ledgers), segments_with_usable_integral=sum(r['usable_intervals'] > 0 for r in ledgers),
        segments_with_strict_integral=sum(r['strict_intervals'] > 0 for r in ledgers),
        single_observation_segments=sum(r['observations'] == 1 for r in ledgers),
        usable_intervals=sum(r['usable_surface_interval_valid'] for r in flat),
        strict_intervals=sum(r['interval_valid'] for r in flat),
        instantaneous_power_rows_reproduced_exact=True, online_offline_energy_rows_exact=True,
        batch_check=batch, final_active_segment_ledgers=[r for r in ledgers if r['present_at_final_event']],
        policy=POLICY, simulation_evolved=False, grouping_changed=False, tracking_changed=False,
        live_power_or_energy_added=False, input_sha256=fingerprints,
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), Path('experiments/turbulence/periodic_group_energy.py'),
             Path('experiments/wind_bubble/streaming_products.py'))},
        output_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
        scope='Saved-data segment integrals and bookkeeping; no physical identity, wind ownership, time-cadence convergence or conserved gas-energy-budget validation.')
    (output/'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('passed', 'events', 'retained_group_observations', 'segments',
        'segments_with_usable_integral', 'segments_with_strict_integral', 'single_observation_segments',
        'usable_intervals', 'strict_intervals', 'final_active_segment_ledgers')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--power-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    run(parser.parse_args())
