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
from experiments.wind_bubble.streaming_products import load_event, compare_tree


def review(root, output):
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError('Use a fresh review directory.')
    meta = json.loads((root/'metadata.json').read_text())
    tracking = root/'online/tracking'
    tracked = json.loads((tracking/'metadata.json').read_text())
    if meta['status'] != 'complete' or tracked['status'] != 'complete':
        raise ValueError('Require completed simulation and tracking.')
    output.mkdir(parents=True)
    writer = GroupEnergyWriter(output/'replay')
    rows, hashes = [], {}
    hashes[str(root/'metadata.json')] = hashlib.sha256((root/'metadata.json').read_bytes()).hexdigest()
    try:
        for i, time in enumerate(meta['actual_times']):
            paths = [root/'online'/f'surfaces_{i:04d}.npz', tracking/f'groups_{i:04d}.npz',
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
                compare_tree(current, json.loads(p.read_text()), f'power_replay_{i}')
            rows.extend(current)
        writer.close()
    except Exception:
        writer.close(success=False)
        raise
    retained = [r for r in rows if r['segment_id'] is not None]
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
        axes[1].plot(times, energy, '.-', color=color)
        axes[2].plot(times, coverage, '.-', color=color)
    axes[0].set(ylabel='Measured group power', title='Filled points: integration-eligible; open points: partial measurement')
    axes[1].set(ylabel='Segment measured energy', title='Combinations/separations start new integrals; invalid intervals add nothing')
    axes[2].set(ylabel='Flux-covered area / area', xlabel='Actual simulation time', ylim=(-.03, 1.03))
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle('Measured power and covered energy of detected geometric groups')
    fig.text(.08, .015, 'Colors can repeat after 20 segments; this is an accounting/coverage review, not a physical ancestry claim. All quantities are in code units.', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .97))
    fig.savefig(output/'group_power_and_energy.png', dpi=150)
    plt.close(fig)
    for p, h in hashes.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h:
            raise ValueError('Review input changed: '+p)
    summary = dict(passed=True, root=str(root), events=len(meta['actual_times']),
        group_observations=len(retained), continuation_segments=len(segments),
        integration_eligible_observations=sum(r['integration_eligible'] for r in retained),
        integrated_intervals=sum(r['interval_valid'] for r in retained),
        combination_child_observations=sum(r['transition'] == 'combination' for r in retained),
        separation_child_observations=sum(r['transition'] == 'separation' for r in retained),
        online_power_replayed=(tracking/'power').exists(),
        input_sha256=hashes, source_sha256={str(Path(__file__)): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        scope='Saved-catalog power/energy accounting and quality review; no new physical shock validation.')
    (output/'verification.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith('sha256')}, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    review(args.root, args.output_dir)
