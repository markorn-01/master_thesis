"""Bounded full-stream equivalence and host timing for batched point support.

Load the original two matcher modules from the benchmark's Git revision and
verify their recorded hashes. Compare that frozen reference, the refactored
default and the opt-in batched path on the same saved catalogs. GPU outputs
and their manifests are never rewritten to accept the implementation changes.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time
import types
from unittest.mock import patch

import numpy as np

import experiments.turbulence.streaming_history as streaming
from experiments.astrolink.expanded_event_tracking import expanded_tracking
from experiments.turbulence.batched_support import batched_expanded_tracking
from experiments.turbulence.benchmark_tracking import check_delta, file_hash
from experiments.turbulence.group_periodic import sorted_edges
from experiments.turbulence.tracking_products import load_delta


CHANGED_REFERENCE_FILES = ('experiments/astrolink/event_tracking.py',
    'experiments/astrolink/expanded_event_tracking.py')


def frozen_reference(benchmark):
    source = benchmark['modes']['tracked']['source']
    modules = []; snapshots = {}
    for path in CHANGED_REFERENCE_FILES:
        code = subprocess.check_output(['git','show',source['commit']+':'+path])
        if hashlib.sha256(code).hexdigest() != source['sha256'][path]:
            raise ValueError('Frozen source does not match the measured benchmark: '+path)
        module = types.ModuleType('frozen_'+Path(path).stem)
        exec(compile(code,'<frozen '+path+'>','exec'),module.__dict__)
        modules.append(module); snapshots[path] = code
    original, expanded = modules
    # Reconnect imports to the frozen module, rather than the current checkout.
    for name in ('_event_candidates','_tracking_result','event_tracking'):
        setattr(expanded,name,getattr(original,name))
    for path, sha in source['sha256'].items():
        if path not in CHANGED_REFERENCE_FILES and file_hash(path) != sha:
            raise ValueError('An undeclared benchmark dependency changed: '+path)
    return expanded.expanded_tracking,snapshots


def replay(catalogs,matcher):
    tracker = streaming.PeriodicStreamingShockHistory(); deltas = []; times = []
    with patch.object(streaming,'expanded_tracking',matcher):
        for catalog in catalogs:
            start = time.perf_counter(); delta = tracker.push(catalog)
            times.append(time.perf_counter()-start); deltas.append(delta)
        start = time.perf_counter(); final = tracker.finish()
        closing = time.perf_counter()-start
    return deltas,final,sum(times)+closing


def compare_streams(actual,expected):
    if len(actual) != len(expected): raise AssertionError('Different stream lengths.')
    maximum = 0.; exact = 0
    for a,b in zip(actual,expected):
        for key in a['partition']:
            aa,bb = (sorted_edges(a['partition'][key]),sorted_edges(b['partition'][key])) if key == 'edges' else (a['partition'][key],b['partition'][key])
            if not np.array_equal(aa,bb): raise AssertionError('Partition changed: '+key)
        x,y = ({k:v for k,v in d.items() if k != 'partition'} for d in (a,b))
        maximum = max(maximum,check_delta(x,y)); exact += x == y
    return dict(events=len(actual),complete_records_exact=exact,maximum_candidate_score_roundoff=maximum,
        decisions_ids_statistics_exact=True,partitions_exact=True)


def run(args):
    root = args.benchmark_dir; benchmark = json.loads((root/'benchmark.json').read_text())
    if benchmark['status'] != 'complete' or not benchmark['verification']['passed']:
        raise ValueError('Require a successful original benchmark.')
    for name,sha in benchmark['verification']['input_sha256'].items():
        if file_hash(root/name) != sha: raise ValueError('Benchmark input changed: '+name)
    reference,snapshots = frozen_reference(benchmark)
    directory = root/'tracked/trial_00/products'; count = benchmark['plan']['num_analysis']
    catalogs = []
    for i in range(count):
        with np.load(directory/f'surfaces_{i:04d}.npz',allow_pickle=False) as archive:
            catalogs.append({k:archive[k].copy() for k in archive.files})
    # Warmups also establish a checked reference. No file load or comparison is timed.
    original,final,_ = replay(catalogs,reference)
    for i,delta in enumerate(original):
        check_delta({k:v for k,v in delta.items() if k != 'partition'},load_delta(directory/'tracking',i))
        with np.load(directory/'tracking'/f'partition_{i:04d}.npz') as saved:
            for key,values in delta['partition'].items():
                a,b = (sorted_edges(values),sorted_edges(saved[key])) if key == 'edges' else (values,saved[key])
                if not np.array_equal(a,b): raise AssertionError('Frozen reference differs from recorded partitions.')
    if final != json.loads((directory/'tracking/finish.json').read_text()):
        raise AssertionError('Frozen reference differs from recorded final counters.')
    default,default_final,_ = replay(catalogs,expanded_tracking)
    default_check = compare_streams(default,original)
    if default_final != final: raise AssertionError('Refactored default final counters differ.')
    del default
    fast,fast_final,_ = replay(catalogs,batched_expanded_tracking)
    fast_check = compare_streams(fast,original)
    if fast_final != final: raise AssertionError('Batched final counters differ.')
    del fast
    timings = dict(reference=[],batched=[]); order = []
    for repeat in range(args.repeats):
        modes = ['reference','batched'] if repeat%2 == 0 else ['batched','reference']
        for mode in modes:
            gc.collect()
            deltas,finish,seconds = replay(catalogs,reference if mode == 'reference' else batched_expanded_tracking)
            compare_streams(deltas,original)
            if finish != final: raise AssertionError('Repeated final counters differ.')
            timings[mode].append(seconds); order.append(mode); del deltas
            print(f'{mode} host tracker: {seconds:.3f}s; repeated decisions unchanged',flush=True)
    medians = {k:statistics.median(v) for k,v in timings.items()}
    args.output_dir.mkdir(parents=True,exist_ok=False)
    references = args.output_dir/'reference_sources'; references.mkdir()
    for path,code in snapshots.items(): (references/Path(path).name).write_bytes(code)
    paths = [Path(__file__),Path('experiments/turbulence/batched_support.py'),
        *map(Path,CHANGED_REFERENCE_FILES),Path('tests/experiments/test_batched_periodic_support.py')]
    report = dict(passed=True,events=count,adjacent_gate_records=2*(count-1),
        default_versus_frozen=default_check,batched_versus_frozen=fast_check,
        final_counters_exact=True,group_observations=final['group_observations'],segment_count=final['segment_count'],
        tracking_relationships=final['tracking_event_count'],
        timing_repeats=args.repeats,timing_order=order,host_tracker_seconds=timings,host_median_seconds=medians,
        local_host_tracker_speedup=medians['reference']/medians['batched'],
        hostname=platform.node(),python=platform.python_version(),numpy=np.__version__,
        recorded_reference_commit=benchmark['modes']['tracked']['source']['commit'],
        reference_source_sha256={k:hashlib.sha256(v).hexdigest() for k,v in snapshots.items()},
        benchmark_sha256=file_hash(root/'benchmark.json'),
        source_sha256={str(p):file_hash(p) for p in paths},
        default_matcher_uses_batched_support=False,acceptance_rules_changed=False,gpu_workflow_speedup_measured=False,
        scope='Uninstrumented host tracker push/finish on preloaded saved catalogs, excluding file reads/writes, hydro, device transfers and verification. Same warmup and alternating measured order. Historical code and GPU artifacts are preserved; not a new whole-workflow/GPU benchmark.')
    (args.output_dir/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if not k.endswith('sha256')},indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark_dir',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    args = parser.parse_args()
    if args.repeats < 1: parser.error('Require at least one measured repetition.')
    run(args)
