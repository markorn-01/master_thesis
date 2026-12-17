"""Exercise the new host hook on the accepted saved pilot, without new hydro.

Both input streams are explicitly marked as saved-catalog replay. Compare
against the previously accepted postprocessed energy, not just another writer.
"""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.turbulence.review_periodic_power import load_catalog, compare_measurements
from experiments.turbulence.review_wind_pilot import review
from experiments.turbulence.wind_energy_products import WindEnergyTrackingProducts, load_energy_event, verify_energy_products


def run(args):
    root, baseline, output = Path(args.run_dir), Path(args.energy_dir), Path(args.output_dir)
    data = review(root)
    accepted = json.loads((baseline/'verification.json').read_text())
    if not accepted['passed'] or accepted['events'] != len(data['metadata']['actual_times']):
        raise ValueError('Require accepted energy from this event schedule.')
    for kind in ('input_sha256', 'source_sha256', 'output_sha256'):
        for name, sha in accepted[kind].items():
            path = baseline/name if kind == 'output_sha256' else Path(name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError('Accepted energy evidence changed: '+str(path))
    expected = json.loads((baseline/'group_energy_history.json').read_text())
    output.mkdir(parents=True, exist_ok=False)
    writers = []; succeeded = False
    try:
        for side, backend in (('online/tracking', 'batched'), ('offline_tracking_reference', 'reference')):
            writers.append(WindEnergyTrackingProducts(output/side, support_backend=backend,
                catalog_input='saved_catalog_verification_replay'))
        for event in range(len(data['metadata']['actual_times'])):
            for writer, side in zip(writers, ('online', 'offline_reference')):
                current = load_catalog(root/side/f'surfaces_{event:04d}.npz')
                writer.receive(current)
            rows = load_energy_event(output/'online/tracking/energy', event)
            compare_measurements(rows, [r for r in expected if r['event'] == event], exact=True)
        succeeded = True
    finally:
        for writer in writers:
            writer.close(success=succeeded)
    result = verify_energy_products(output, catalog_root=root, require_live_input=False)
    report = dict(result, accepted_saved_energy_rows_exact=True, simulation_evolved=False,
        original_simulation_or_tracking_modified=False,
        accepted_energy_verification_sha256=hashlib.sha256((baseline/'verification.json').read_bytes()).hexdigest(),
        accepted_energy_history_sha256=hashlib.sha256((baseline/'group_energy_history.json').read_bytes()).hexdigest(),
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Saved-data exercise of the new in-memory consumer: two explicitly labeled replay inputs, exact accepted-energy agreement, independent batch check. Not a new live hydrodynamic validation.')
    (output/'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: report[key] for key in ('passed', 'compared_energy_events',
        'compared_energy_group_observations', 'energy_full_records_exact',
        'accepted_saved_energy_rows_exact', 'simulation_evolved')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--energy-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    run(parser.parse_args())
