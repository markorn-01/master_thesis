"""Read back copied live wind-energy products without altering GPU evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_cadence_tracking import evidence_path
from experiments.turbulence.periodic_group_energy import POLICY as ENERGY_POLICY, PeriodicEnergyAccumulator, check_energy_sequence
from experiments.turbulence.periodic_group_power import POLICY as POWER_POLICY, group_measurements
from experiments.turbulence.review_periodic_energy import make_figure, segment_summaries
from experiments.turbulence.review_periodic_power import compare_measurements, load_catalog
from experiments.turbulence.review_wind_pilot import review as review_wind
from experiments.turbulence.tracking_products import load_delta
from experiments.turbulence.wind_energy_products import load_energy_event


def validate_metadata(metadata, tracking, events, *, live):
    expected_input = 'current_in_memory_catalog' if live else 'saved_catalog_verification_replay'
    if (metadata['status'] != 'complete' or metadata['events'] != events
            or metadata['catalog_input'] != expected_input
            or metadata['input_catalogs_read_from_disk'] != (not live)
            or metadata['retained_geometry_bytes'] != 0
            or metadata['power_policy'] != POWER_POLICY or metadata['energy_policy'] != ENERGY_POLICY
            or tracking['status'] != 'complete' or tracking['events'] != events
            or not tracking.get('energy_integration_enabled')
            or metadata['group_observations'] != tracking['group_observations']):
        raise ValueError('Incomplete, incompatible or incorrectly labeled live/replay energy metadata.')


def check_fingerprints(mapping):
    """Resolve only the known copied checkout prefix; preserve original reports."""
    result = {}
    for name, sha in mapping.items():
        path = evidence_path(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('Copied live-energy evidence differs: '+str(path))
        result[str(path)] = sha
    return result


def review(root):
    root = Path(root); data = review_wind(root)
    times = data['metadata']['actual_times']; events = len(times)
    if not data['metadata'].get('tracking_energy_integration'):
        raise ValueError('Require an explicitly enabled live-energy run.')
    recorded = json.loads((root/'energy_equivalence.json').read_text())
    if not recorded['passed'] or recorded['compared_energy_events'] != events:
        raise ValueError('Require accepted recorded GPU energy verification.')
    fingerprints = dict(data['summary']['input_sha256'])
    fingerprints.update(check_fingerprints(recorded['input_sha256']))
    fingerprints.update(check_fingerprints(recorded['source_sha256']))
    directories = (root/'online/tracking', root/'offline_tracking_reference')
    metadata = []
    for side, directory in enumerate(directories):
        energy = directory/'energy'
        meta = json.loads((energy/'metadata.json').read_text())
        tracking = json.loads((directory/'metadata.json').read_text())
        validate_metadata(meta, tracking, events, live=side == 0)
        fingerprints.update(check_fingerprints(meta['source_sha256']))
        if sorted(energy.glob('event_*.json.gz')) != [energy/f'event_{i:04d}.json.gz' for i in range(events)]:
            raise ValueError('Missing or duplicated energy event files.')
        metadata.append(meta)
    accumulators = [PeriodicEnergyAccumulator(), PeriodicEnergyAccumulator()]
    sequence = []; deltas = []; expected_csv = [[], []]
    for event, time in enumerate(times):
        saved = [load_energy_event(directory/'energy', event) for directory in directories]
        compare_measurements(*saved, exact=True)
        for side, (directory, catalog_dir) in enumerate(zip(directories, ('online', 'offline_reference'))):
            delta = load_delta(directory, event)
            with np.load(directory/f'partition_{event:04d}.npz', allow_pickle=False) as archive:
                labels = archive['labels'].copy()
            measured = group_measurements(load_catalog(root/catalog_dir/f'surfaces_{event:04d}.npz'), labels, delta['nodes'])
            for row in measured:
                row.update(event=event, time=float(time))
            fresh = accumulators[side].push(measured, delta)
            compare_measurements(saved[side], fresh, exact=True)
            expected_csv[side].extend({key: '' if value is None else str(value) for key, value in row.items()} for row in saved[side])
        sequence.append(saved[0]); deltas.append(load_delta(directories[0], event))
    for side, directory in enumerate(directories):
        with (directory/'energy/history.csv').open() as stream:
            if list(csv.DictReader(stream)) != expected_csv[side]:
                raise ValueError('Energy CSV differs from its event records.')
    batch = check_energy_sequence(sequence, deltas)
    ledgers = segment_summaries(sequence)
    count = sum(r['segment_id'] is not None for rows in sequence for r in rows)
    if count != recorded['compared_energy_group_observations'] or any(m['group_observations'] != count for m in metadata):
        raise ValueError('Energy observation counters differ from reproduced records.')
    for path in (root/'energy_equivalence.json', *[p/'energy/metadata.json' for p in directories]):
        fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = dict(passed=True, events=events, retained_group_observations=count,
        primary_fields_checked=data['summary']['primary_fields_checked'], primary_fields_exact=data['summary']['primary_fields_exact'],
        copied_input_and_source_fingerprints_match=True, energy_online_offline_rows_exact=True,
        local_fresh_power_and_energy_rows_exact=True, csv_readback_passed=True,
        batch_check=batch, segments=len(ledgers), segments_with_integrated_intervals=sum(r['usable_intervals'] > 0 for r in ledgers),
        single_observation_segments=sum(r['observations'] == 1 for r in ledgers),
        final_active_segment_ledgers=[r for r in ledgers if r['present_at_final_event']],
        mass_expected_injection_max_relative_error=data['summary']['mass_expected_injection_max_relative_error'],
        local_tracking_records_exact=data['summary']['local_tracking_records_exact'],
        local_tracking_decisions_and_statistics_exact=True,
        local_tracking_candidate_score_max_absolute_difference=data['summary']['local_candidate_score_max_absolute_difference'],
        recorded_final_gas_state_exact=data['summary']['recorded_final_state_exact'],
        final_full_state_independently_rechecked=False, online_energy_catalogs_read_from_disk=False,
        source_ownership_established=False, physical_identity_established=False,
        input_sha256=fingerprints,
        scope='Copied-product/source verification, fresh periodic power/energy replay and independent batch arithmetic. No new hydro or independent full-state, physical identity, wind-owned energy or gas-energy-budget validation.')
    check_fingerprints(fingerprints)
    return dict(data=data, sequence=sequence, ledgers=ledgers, summary=summary)


def run(args):
    result = review(args.run_dir); output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    make_figure(result['sequence'], result['data']['metadata'], output/'live_group_energy.png')
    (output/'segment_energy_summary.json').write_text(json.dumps(result['ledgers'], indent=2, allow_nan=False)+'\n')
    summary = result['summary']
    summary['source_sha256'] = {str(Path(__file__)): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    summary['output_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    (output/'local_review.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: value for key, value in summary.items() if not key.endswith('_sha256')}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    run(parser.parse_args())
