"""Periodic tracking products for the existing in-memory catalog consumer hook."""
import csv
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory


GROUP_FIELDS=('node_id','event','time','group','segment_id','previous_group','inherited',
    'surface_samples','valid_mach_samples','invalid_mach_samples','mach_p16','median_mach','mach_p84',
    'upstream_source_overlaps','downstream_source_overlaps','original_rows_sha256','original_positions_sha256',
    'segment_label','start_reason')


def tracking_source_files():
    return [Path(__file__),Path('experiments/turbulence/streaming_history.py'),
        Path('experiments/turbulence/batched_support.py'),
        Path('experiments/turbulence/build_segment_history.py'),Path('experiments/turbulence/animate_spatial.py'),
        *[Path('experiments/astrolink')/(name+'.py') for name in ('streaming_history','continuation_segments',
          'surface_history','shock_connectivity','event_tracking','expanded_event_tracking','periodic_geometry')],
        Path('experiments/wind_bubble/build_group_history_table.py')]


class PeriodicTrackingProducts:
    """receive() consumes the supplied host catalog; never reads source catalogs.

    Emitted deltas are written/discarded. Only the incremental tracker retains
    previous geometry. close(success=False) marks incomplete products failed.
    """
    _tracker_type=PeriodicStreamingShockHistory

    def __init__(self,directory,*,catalog_input='current_in_memory_catalog',support_backend='reference'):
        if catalog_input not in ('current_in_memory_catalog','saved_catalog_verification_replay'):
            raise ValueError('Specify the actual input path for tracking provenance.')
        self.tracker=self._tracker_type(support_backend=support_backend)
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=False)
        self.events=0;self.groups=0;self.closed=False;self.failed=False
        self.stream=(self.directory/'group_history.csv').open('x',newline='')
        self.csv=csv.DictWriter(self.stream,fieldnames=GROUP_FIELDS);self.csv.writeheader()
        self.metadata=dict(status='running',mode='periodic_adjacent_two_gate_incremental',events=0,group_observations=0,
            catalog_input=catalog_input,input_catalogs_read_from_disk=catalog_input=='saved_catalog_verification_replay',
            support_backend=support_backend,
            settings=asdict(self.tracker.settings),future_event_latency=0,delayed_support_enabled=False,
            physical_identity_established=False,energy_integration_enabled=False,
            source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in tracking_source_files()})
        self._write_metadata()

    def _write_metadata(self):
        (self.directory/'metadata.json').write_text(json.dumps(self.metadata,indent=2)+'\n')

    def receive(self,catalog):
        if self.closed or self.failed:raise ValueError('Tracking writer is closed or failed.')
        try:
            delta=self.tracker.push(catalog);partition=delta.pop('partition')
            np.savez_compressed(self.directory/f'partition_{self.events:04d}.npz',time=delta['time'],**partition)
            with gzip.open(self.directory/f'event_{self.events:04d}.json.gz','wt') as stream:
                json.dump(delta,stream,allow_nan=False)
            self.csv.writerows(delta['group_statistics']);self.stream.flush()
            self.events+=1;self.groups+=len(delta['nodes'])
            self.metadata.update(events=self.events,group_observations=self.groups,last_actual_time=delta['time'],
                footprint=delta['footprint'])
            self._write_metadata()
        except Exception as error:
            self.failed=True;self.metadata.update(status='failed',error=str(error));self._write_metadata();raise

    def close(self,*,success=True):
        if self.closed:return
        try:
            final=self.tracker.finish()
            (self.directory/'finish.json').write_text(json.dumps(final,indent=2)+'\n')
            self.metadata.update(status='complete' if success and not self.failed else 'failed',
                footprint=final['footprint'],segment_count=final['segment_count'],tracking_event_count=final['tracking_event_count'])
        except Exception:
            self.metadata['status']='failed';raise
        finally:
            self.tracker=None;self.stream.close();self.closed=True;self._write_metadata()


def load_delta(directory,index):
    with gzip.open(Path(directory)/f'event_{index:04d}.json.gz','rt') as stream:return json.load(stream)


def verify_saved_replay(root,*,_products_type=PeriodicTrackingProducts):
    """Verification phase only: replay offline-reference catalogs after hydro."""
    from experiments.turbulence.check_periodic_streaming import reproduction_difference
    from experiments.turbulence.group_periodic import sorted_edges
    root=Path(root);online=root/'online/tracking'
    meta=json.loads((online/'metadata.json').read_text())
    if meta['status']!='complete' or meta['input_catalogs_read_from_disk']:
        raise ValueError('Require completed in-memory online tracking.')
    # Verify both online backends against the reference support implementation.
    reference=_products_type(root/'offline_tracking_reference',catalog_input='saved_catalog_verification_replay',
        support_backend='reference')
    succeeded=False
    try:
        for i in range(meta['events']):
            with np.load(root/'offline_reference'/f'surfaces_{i:04d}.npz',allow_pickle=False) as archive:
                reference.receive({key:archive[key].copy() for key in archive.files})
        reference.close();succeeded=True
    finally:reference.close(success=succeeded)
    target=reference.directory
    other=json.loads((target/'metadata.json').read_text())
    for key in ('status','events','group_observations','segment_count','tracking_event_count','settings','footprint'):
        if meta[key]!=other[key]:raise AssertionError('Tracking replay metadata differs: '+key)
    exact=0;maximum=0.;source_hashes={};rows=[[],[]]
    for i in range(meta['events']):
        a,b=load_delta(online,i),load_delta(target,i)
        for key in ('event','time','nodes','tracking_events','relationships','group_statistics','accounting','support_records','footprint'):
            if a[key]!=b[key]:raise AssertionError(f'Online/replay {key} differs at event {i}.')
        if len(a['adjacent_records'])!=len(b['adjacent_records']):raise AssertionError('Tracking gate records differ.')
        maximum=max(maximum,reproduction_difference(a['adjacent_records'],b['adjacent_records']))
        exact+=a==b
        with np.load(online/f'partition_{i:04d}.npz',allow_pickle=False) as x, np.load(target/f'partition_{i:04d}.npz',allow_pickle=False) as y:
            if set(x.files)!=set(y.files):raise AssertionError('Tracking partition schemas differ.')
            for key in x.files:
                aa,bb=(sorted_edges(x[key]),sorted_edges(y[key])) if key=='edges' else (x[key],y[key])
                if not np.array_equal(aa,bb):raise AssertionError(f'Tracking {key} differs at event {i}.')
            for side,(directory,record,labels) in enumerate(((root/'online',a,x['labels']),(root/'offline_reference',b,y['labels']))):
                path=directory/f'surfaces_{i:04d}.npz';source_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path,allow_pickle=False) as catalog:
                    for row in record['group_statistics']:
                        ids=np.flatnonzero(labels==row['group'])
                        if (row['original_rows_sha256']!=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
                                or row['original_positions_sha256']!=hashlib.sha256(catalog['positions'][ids].tobytes()).hexdigest()):
                            raise AssertionError('Tracking statistics do not refer to original source rows.')
                rows[side].extend({key:'' if r[key] is None else str(r[key]) for key in GROUP_FIELDS} for r in record['group_statistics'])
    for side,directory in enumerate((online,target)):
        with (directory/'group_history.csv').open() as stream:
            if list(csv.DictReader(stream))!=rows[side]:raise AssertionError('Tracking CSV differs from emitted observations.')
        for p in directory.iterdir():
            if p.is_file():source_hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(passed=True,streaming_tracking_match=True,tracking_saved_replay_match=True,
        online_support_backend=meta.get('support_backend','reference'),replay_support_backend='reference',
        compared_tracking_events=meta['events'],compared_group_observations=meta['group_observations'],
        tracking_full_records_exact=exact==meta['events'],exact_event_records=exact,
        maximum_record_roundoff=maximum,reproduction_score_atol=1e-12,acceptance_rules_changed=False,
        segment_count=meta['segment_count'],tracking_relationships=meta['tracking_event_count'],
        in_memory_catalog_hook_used=True,online_catalogs_read_from_disk=False,
        final_tracking_geometry_bytes=meta['footprint']['retained_geometry_bytes'],
        delayed_support_enabled=False,physical_identity_established=False,
        input_sha256=source_hashes,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in tracking_source_files()},
        scope='In-simulation host tracking vs saved-catalog replay of the same incremental model. Prior batch agreement is separate; not physical identity, completeness or cost validation.')
    (root/'tracking_equivalence.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
