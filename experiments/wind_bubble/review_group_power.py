"""Replay group-power bookkeeping from saved catalogs and plot its coverage.

This checks the reductions/branch rules without changing detection or tracking.
It is not a physical reference solution for the interacting wind shocks.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.wind_bubble.group_power import GroupEnergyWriter
from experiments.wind_bubble.streaming_products import load_event, compare_tree, check_group_energy_sequence


def review(root, output, side='online'):
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError('Use a fresh review directory.')
    meta = json.loads((root/'metadata.json').read_text())
    if side not in ('online', 'offline_reference'):
        raise ValueError('Unknown catalog side.')
    tracking = root/side/'tracking'
    tracked = json.loads((tracking/'metadata.json').read_text())
    if meta['status'] != 'complete' or tracked['status'] != 'complete':
        raise ValueError('Require completed simulation and tracking.')
    output.mkdir(parents=True)
    writer = GroupEnergyWriter(output/'replay')
    rows, hashes, sequence = [], {}, []
    saved_fields_exact = True
    hashes[str(root/'metadata.json')] = hashlib.sha256((root/'metadata.json').read_bytes()).hexdigest()
    try:
        for i, time in enumerate(meta['actual_times']):
            paths = [root/side/f'surfaces_{i:04d}.npz', tracking/f'groups_{i:04d}.npz',
                     tracking/f'event_{i:04d}.json.gz']
            for p in paths:
                hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
            with np.load(paths[0]) as a, np.load(paths[1]) as b:
                catalog = {k: a[k].copy() for k in a.files}
                labels = b['labels'].copy()
            if float(catalog['time']) != time:
                raise ValueError('Actual time and catalog differ.')
            delta = load_event(tracking, i)
            writer.receive(catalog, labels, delta)
            current = json.loads((output/'replay'/f'event_{i:04d}.json').read_text())
            if (tracking/'power').exists():
                p = tracking/'power'/f'event_{i:04d}.json'
                hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
                saved = json.loads(p.read_text())
                if len(current) != len(saved):
                    raise ValueError('Saved power row count changed.')
                for now, old in zip(current, saved):
                    # Schema 2 adds measurements alongside the strict fields.
                    # Every existing field must still reproduce its saved value.
                    projected = {key: now[key] for key in old}
                    compare_tree(projected, old, f'power_replay_{i}')
                    saved_fields_exact = saved_fields_exact and projected == old
            sequence.append(current)
            rows.extend(current)
        writer.close()
    except Exception:
        writer.close(success=False)
        raise
    retained = [r for r in rows if r['segment_id'] is not None]
    batch_check = check_group_energy_sequence(sequence)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    segments = sorted({r['segment_id'] for r in retained})
    for s in segments:
        data = [r for r in retained if r['segment_id'] == s]
        times = [r['time'] for r in data]
        color = plt.get_cmap('tab20')(s % 20)
        power = [r['measured_power'] if r['integration_eligible'] else np.nan for r in data]
        energy = [np.nan if r['cumulative_measured_energy'] is None else r['cumulative_measured_energy'] for r in data]
        coverage = [np.nan if r['power_coverage_fraction'] is None else r['power_coverage_fraction'] for r in data]
        axes[0].plot(times, power, '.-', color=color)
        partial = [r for r in data if not r['integration_eligible'] and r['measured_power'] is not None]
        axes[0].scatter([r['time'] for r in partial], [r['measured_power'] for r in partial],
                        facecolors='none', edgecolors=[color], marker='o')
        usable = [np.nan if r['cumulative_usable_surface_energy'] is None else r['cumulative_usable_surface_energy'] for r in data]
        axes[1].plot(times, usable, '.-', color=color)
        axes[1].plot(times, energy, 'x--', color=color, alpha=.75)
        axes[2].plot(times, coverage, '.-', color=color)
    axes[0].set(ylabel='Measured group power', title='Filled points: integration-eligible; open points: partial measurement')
    axes[1].set(ylabel='Segment measured energy', title='Solid: usable-surface energy; dashed crosses: strict energy. Branches start fresh.')
    axes[2].set(ylabel='Flux-covered area / area', xlabel='Actual simulation time', ylim=(-.03, 1.03))
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle('Measured power and covered energy of detected geometric groups')
    fig.text(.08, .015, 'Colors can repeat after 20 segments; this is an accounting/coverage review, not a physical ancestry claim. All quantities are in code units.', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .97))
    fig.savefig(output/'group_power_and_energy.png', dpi=150)
    plt.close(fig)
    # Inspect the most populated combined segment explicitly: nearly complete
    # area coverage can coexist with no strict eligible interval.
    combined = [r for r in retained if r['transition'] == 'combination']
    if combined:
        largest = max(combined, key=lambda r: r['surface_samples'])['segment_id']
        data = [r for r in retained if r['segment_id'] == largest]
        times = [r['time'] for r in data]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
        axes[0].plot(times, [r['measured_power'] for r in data], 'o-', color='#087f8c')
        axes[0].set(title='Measured usable-surface power', ylabel='Power')
        axes[1].plot(times, [r['cumulative_usable_surface_energy'] for r in data], 'o-', label='Usable surface', color='#087f8c')
        strict = [r for r in data if r['cumulative_measured_energy'] is not None]
        axes[1].plot([r['time'] for r in strict], [r['cumulative_measured_energy'] for r in strict], 'x--', label='Strict', color='#c66b24')
        axes[1].set(title='Energy within this segment', ylabel='Accumulated measured energy')
        axes[1].legend()
        axes[2].plot(times, [100*r['power_coverage_fraction'] if r['power_coverage_fraction'] is not None else np.nan for r in data], 'o-', color='#087f8c')
        axes[2].set(title='Instantaneous flux-area coverage', ylabel='Usable estimated area (%)')
        for ax in axes:
            ax.set_xlabel('Actual simulation time')
            ax.grid(alpha=.2)
        fig.suptitle(f'G{largest:02d}: strict and usable-surface diagnostics; no missing-area extrapolation')
        fig.savefig(output/'combined_segment_energy.png', dpi=150)
        plt.close(fig)
    segment_rows = []
    for s in segments:
        data = [r for r in retained if r['segment_id'] == s]
        last = data[-1]
        segment_rows.append(dict(segment_id=s, observations=len(data), first_time=data[0]['time'], last_time=last['time'],
            strict_energy=last['cumulative_measured_energy'], strict_covered_duration=last['covered_duration'],
            usable_surface_energy=last['cumulative_usable_surface_energy'],
            usable_surface_covered_duration=last['usable_surface_covered_duration'],
            observed_duration=last['segment_observed_duration'],
            usable_surface_time_fraction=last['usable_surface_time_fraction'],
            usable_surface_area_time_fraction=last['usable_surface_area_time_fraction']))
    with (output/'segments_summary.csv').open('x', newline='') as stream:
        if segment_rows:
            writer = csv.DictWriter(stream, fieldnames=list(segment_rows[0]))
            writer.writeheader(); writer.writerows(segment_rows)
    (output/'segments_summary.json').write_text(json.dumps(segment_rows, indent=2)+'\n')
    for p, h in hashes.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h:
            raise ValueError('Review input changed: '+p)
    summary = dict(passed=True, root=str(root), side=side, events=len(meta['actual_times']),
        group_observations=len(retained), continuation_segments=len(segments),
        integration_eligible_observations=sum(r['integration_eligible'] for r in retained),
        integrated_intervals=sum(r['interval_valid'] for r in retained),
        combination_child_observations=sum(r['transition'] == 'combination' for r in retained),
        separation_child_observations=sum(r['transition'] == 'separation' for r in retained),
        online_power_replayed=side == 'online' and (tracking/'power').exists(),
        saved_power_replayed=(tracking/'power').exists(), saved_fields_exact=saved_fields_exact,
        **batch_check,
        input_sha256=hashes, source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__), Path('experiments/wind_bubble/group_power.py'), Path('experiments/wind_bubble/streaming_products.py'))},
        scope='Saved-catalog power/energy accounting and quality review; no new physical shock validation.')
    (output/'verification.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith('sha256')}, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--side', choices=('online', 'offline_reference'), default='online')
    args = parser.parse_args()
    review(args.root, args.output_dir, args.side)
