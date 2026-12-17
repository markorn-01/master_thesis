"""Fresh-process, one-catalog-at-a-time periodic replay with no batch reference."""
import argparse
import csv
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory


def replay(root,output):
    root,output=Path(root),Path(output)
    metadata=json.loads((root/'metadata.json').read_text())
    if (metadata.get('status')!='complete' or not metadata.get('periodic_analysis')
            or metadata.get('mhd') or metadata.get('winds')):
        raise ValueError('Require a completed source-free periodic hydro sequence.')
    times=np.asarray(metadata['actual_times'],dtype=float)
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('Require increasing finite actual event times.')
    expected=[root/'online'/f'surfaces_{i:04d}.npz' for i in range(len(times))]
    if sorted((root/'online').glob('surfaces_*.npz'))!=expected:
        raise ValueError('Catalog files do not match the recorded schedule.')
    sources=[Path(__file__),Path('experiments/turbulence/streaming_history.py'),
        Path('experiments/turbulence/animate_spatial.py'),Path('experiments/turbulence/build_segment_history.py'),
        Path('experiments/astrolink/streaming_history.py'),Path('experiments/astrolink/continuation_segments.py'),
        Path('experiments/astrolink/shock_connectivity.py'),Path('experiments/astrolink/surface_history.py'),
        Path('experiments/astrolink/event_tracking.py'),Path('experiments/astrolink/expanded_event_tracking.py'),
        Path('experiments/astrolink/periodic_geometry.py'),Path('experiments/wind_bubble/build_group_history_table.py')]
    source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    inputs={str(root/'metadata.json'):hashlib.sha256((root/'metadata.json').read_bytes()).hexdigest()}
    output.mkdir(parents=True,exist_ok=False)
    tracker=PeriodicStreamingShockHistory();max_catalogs=0;max_bytes=0;max_mapping=0
    with (output/'footprint.csv').open('w',newline='') as stream:
        writer=None
        for index,(path,time) in enumerate(zip(expected,times)):
            inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path,allow_pickle=False) as archive:
                catalog={key:archive[key].copy() for key in archive.files}
            if float(catalog['time'])!=time:raise ValueError('Actual event time differs from the saved schedule.')
            delta=tracker.push(catalog);partition=delta.pop('partition')
            np.savez_compressed(output/f'partition_{index:04d}.npz',time=time,**partition)
            with gzip.open(output/f'event_{index:04d}.json.gz','wt') as target:
                json.dump(delta,target,allow_nan=False)
            row=dict(event=index,time=float(time),**delta['footprint'])
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
            writer.writerow(row)
            max_catalogs=max(max_catalogs,row['retained_geometry_catalogs'])
            max_bytes=max(max_bytes,row['retained_geometry_bytes'])
            max_mapping=max(max_mapping,row['retained_group_mapping_entries'])
            print(f"event {index:02d}: {len(delta['nodes'])} groups; retained catalogs={row['retained_geometry_catalogs']}",flush=True)
            del delta,partition,catalog
    final=tracker.finish()
    (output/'finish.json').write_text(json.dumps(final,indent=2)+'\n')
    for path,sha in {**inputs,**source_hashes}.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:
            raise AssertionError('Input or source changed during replay: '+path)
    report=dict(replay_completed=True,events=len(times),settings=asdict(tracker.settings),
        segment_count=final['segment_count'],group_observations=final['group_observations'],
        tracking_event_count=final['tracking_event_count'],reference_histories_loaded=False,
        batch_comparison_performed=False,delayed_support_enabled=False,physical_identity_established=False,
        max_retained_geometry_catalogs=max_catalogs,max_retained_geometry_bytes=max_bytes,
        max_retained_group_mapping_entries=max_mapping,
        max_processing_geometry_catalogs=final['footprint']['max_processing_geometry_catalogs'],
        max_processing_geometry_bytes=final['footprint']['max_processing_geometry_bytes'],
        final_retained_geometry_bytes=final['footprint']['retained_geometry_bytes'],
        memory_scope='Owned positions/normals/labels only. Excludes caller catalogs, partitions, output deltas, matcher temporaries and Python metadata; not process/GPU memory or a benchmark.',
        workflow_scope='One sparse catalog loaded, processed and written at a time; the tracker retains no complete history. Caller fingerprint bookkeeping grows with file count.',
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        input_sha256=inputs,source_sha256=source_hashes,
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()})
    (output/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('replay_completed','events','segment_count','group_observations',
        'max_retained_geometry_catalogs','max_processing_geometry_catalogs','final_retained_geometry_bytes')},indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();replay(args.run_dir,args.output_dir)
