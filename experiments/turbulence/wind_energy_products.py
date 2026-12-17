"""Opt-in live periodic power/energy products on the existing wind tracker.

The ordered tracker hook supplies current host catalogs and emitted deltas.
Only explicit post-run verification reads saved catalogs or energy products.
"""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.periodic_group_energy import POLICY as ENERGY_POLICY, PeriodicEnergyAccumulator, check_energy_sequence
from experiments.turbulence.periodic_group_power import POLICY as POWER_POLICY, group_measurements
from experiments.turbulence.review_periodic_power import compare_measurements, load_catalog
from experiments.turbulence.tracking_products import load_delta
from experiments.turbulence.wind_integration import WindPilotWriter, WindTrackingProducts, WindStreamingShockHistory


def source_files():
    return [Path(__file__), Path('experiments/turbulence/periodic_group_power.py'),
            Path('experiments/turbulence/periodic_group_energy.py'),
            Path('experiments/wind_bubble/streaming_products.py')]


def load_energy_event(directory, event):
    with gzip.open(Path(directory)/f'event_{event:04d}.json.gz', 'rt') as stream:
        return json.load(stream)


class PeriodicEnergyProducts:
    """Write/discard event rows; retain only the scalar accumulator carry."""
    def __init__(self, directory, *, catalog_input):
        if catalog_input not in ('current_in_memory_catalog', 'saved_catalog_verification_replay'):
            raise ValueError('Specify actual catalog-input provenance.')
        self.directory = Path(directory); self.directory.mkdir(parents=True, exist_ok=False)
        self.accumulator = PeriodicEnergyAccumulator()
        self.events = 0; self.groups = 0; self.closed = False; self.failed = False
        self.stream = (self.directory/'history.csv').open('x', newline=''); self.csv = None
        self.metadata = dict(status='running', events=0, group_observations=0,
            catalog_input=catalog_input, input_catalogs_read_from_disk=catalog_input != 'current_in_memory_catalog',
            power_policy=POWER_POLICY, energy_policy=ENERGY_POLICY,
            retained_geometry_bytes=0, physical_identity_established=False, source_ownership_established=False,
            source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files()})
        self._write_metadata()

    def _write_metadata(self):
        (self.directory/'metadata.json').write_text(json.dumps(self.metadata, indent=2)+'\n')

    def receive(self, catalog, labels, delta):
        if self.closed or self.failed:
            raise ValueError('Energy writer is closed or failed.')
        try:
            if float(catalog['time']) != delta['time']:
                raise ValueError('Catalog and tracking times differ.')
            measured = group_measurements(catalog, labels, delta['nodes'])
            for row in measured:
                row.update(event=delta['event'], time=delta['time'])
            rows = self.accumulator.push(measured, delta)
            with gzip.open(self.directory/f'event_{self.events:04d}.json.gz', 'wt') as stream:
                json.dump(rows, stream, allow_nan=False)
            for row in rows:
                if self.csv is None:
                    self.csv = csv.DictWriter(self.stream, fieldnames=list(row)); self.csv.writeheader()
                self.csv.writerow(row)
            self.stream.flush(); self.events += 1
            self.groups += len(delta['nodes'])
            self.metadata.update(events=self.events, group_observations=self.groups, last_actual_time=delta['time'])
            self._write_metadata()
        except Exception as error:
            self.failed = True; self.metadata.update(status='failed', error=str(error)); self._write_metadata()
            raise

    def close(self, *, success=True):
        if self.closed:
            return
        self.stream.close(); self.accumulator = None; self.closed = True
        self.metadata.update(status='complete' if success and not self.failed else 'failed', retained_geometry_bytes=0)
        self._write_metadata()


class _WindEnergyHistory(WindStreamingShockHistory):
    energy_hook = None

    def push(self, catalog):
        delta = super().push(catalog)
        if self.energy_hook is not None:
            self.energy_hook(catalog, delta['partition']['labels'], delta)
        return delta


class WindEnergyTrackingProducts(WindTrackingProducts):
    _tracker_type = _WindEnergyHistory

    def __init__(self, *args, **kwargs):
        self.energy = None
        super().__init__(*args, **kwargs)
        try:
            self.energy = PeriodicEnergyProducts(self.directory/'energy', catalog_input=self.metadata['catalog_input'])
            self.tracker.energy_hook = self.energy.receive
            self.metadata.update(energy_integration_enabled=True, surface_integrated_power_enabled=True,
                                 energy_scope='Measured geometric continuation segments; no wind ownership or gas-energy budget.')
            self.metadata['source_sha256'].update(self.energy.metadata['source_sha256'])
            self._write_metadata()
        except Exception:
            self.close(success=False)
            raise

    def close(self, *, success=True):
        ok = False
        try:
            super().close(success=success)
            ok = success and not self.failed and self.metadata['status'] == 'complete'
        finally:
            if self.energy is not None:
                self.energy.close(success=ok)


class WindEnergyPilotWriter(WindPilotWriter):
    def __init__(self, *args, track=False, support_backend='batched', **kwargs):
        if not track:
            raise ValueError('Energy integration requires accepted tracking segments.')
        super().__init__(*args, track=False, support_backend=support_backend, **kwargs)
        try:
            self.primary.tracking = WindEnergyTrackingProducts(self.path/'tracking', support_backend=support_backend)
        except Exception:
            self.primary.close(success=False)
            raise


def verify_energy_products(root, *, catalog_root=None, require_live_input=True):
    """Readback phase: exact online/replay rows, fresh reduction and batch sums."""
    root = Path(root); catalogs = root if catalog_root is None else Path(catalog_root)
    tracking = (root/'online/tracking', root/'offline_tracking_reference')
    energy = [p/'energy' for p in tracking]
    metadata = [json.loads((p/'metadata.json').read_text()) for p in energy]
    if (any(m['status'] != 'complete' for m in metadata) or metadata[0]['events'] != metadata[1]['events']
            or metadata[0]['events'] < 1
            or (require_live_input and metadata[0]['input_catalogs_read_from_disk'])
            or not metadata[1]['input_catalogs_read_from_disk']):
        raise ValueError('Require completed current-catalog energy and explicit saved replay.')
    sequence = []; deltas = []; fingerprints = {}; expected_csv = [[], []]
    for event in range(metadata[0]['events']):
        online_rows = load_energy_event(energy[0], event)
        replay_rows = load_energy_event(energy[1], event)
        compare_measurements(online_rows, replay_rows, exact=True)
        for side, (directory, rows, catalog_dir) in enumerate(zip(tracking, (online_rows, replay_rows), ('online', 'offline_reference'))):
            delta = load_delta(directory, event)
            path = catalogs/catalog_dir/f'surfaces_{event:04d}.npz'
            partition = directory/f'partition_{event:04d}.npz'
            with np.load(partition, allow_pickle=False) as archive:
                labels = archive['labels'].copy()
            expected = group_measurements(load_catalog(path), labels, delta['nodes'])
            for row in expected:
                row.update(event=event, time=delta['time'])
            compare_measurements([{key: row[key] for key in expected_row} for row, expected_row in zip(rows, expected)],
                                 expected, exact=True)
            if len(rows) != len(expected):
                raise ValueError('Energy row count differs from fresh power reduction.')
            expected_csv[side].extend({key: '' if value is None else str(value) for key, value in row.items()} for row in rows)
            for p in (path, partition, directory/f'event_{event:04d}.json.gz', energy[side]/f'event_{event:04d}.json.gz'):
                fingerprints[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        sequence.append(online_rows); deltas.append(load_delta(tracking[0], event))
    batch = check_energy_sequence(sequence, deltas)
    for side, directory in enumerate(energy):
        with (directory/'history.csv').open() as stream:
            if list(csv.DictReader(stream)) != expected_csv[side]:
                raise ValueError('Energy CSV differs from emitted event records.')
        for name, sha in metadata[side]['source_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != sha:
                raise ValueError('Energy source changed: '+name)
        for p in (directory/'metadata.json', directory/'history.csv'):
            fingerprints[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    count = sum(r['segment_id'] is not None for rows in sequence for r in rows)
    if any(m['group_observations'] != count for m in metadata):
        raise ValueError('Energy metadata group counters differ from records.')
    report = dict(passed=True, compared_energy_events=len(sequence), compared_energy_group_observations=count,
        energy_full_records_exact=True, periodic_power_batch_reduction_matches=True,
        periodic_segment_energy_batch_matches=True, batch_check=batch,
        online_energy_catalogs_read_from_disk=metadata[0]['input_catalogs_read_from_disk'],
        retained_energy_geometry_bytes=0, source_ownership_established=False, physical_identity_established=False,
        input_sha256=fingerprints, source_sha256=metadata[0]['source_sha256'],
        scope=('Current-catalog power/energy vs saved-catalog replay and scalar batch sums.' if require_live_input else
               'Saved-catalog exercise of the host consumer hook and scalar batch sums; no new hydro run.')+
              ' Not physical identity, wind-only heating, time-cadence convergence or a conserved gas-energy budget.')
    (root/'energy_equivalence.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report
