"""Measure the added complete-workflow cost of periodic live tracking.

Two sequential fresh workers use identical hydro, analysis and primary output.
Only the in-memory periodic tracking consumer differs. Explicit preparation/
compilation and one full warmup are excluded from measured repetitions.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time

from experiments.wind_bubble.benchmark_online_analysis import parse_gpu_rows, planned_memory
from experiments.wind_bubble.benchmark_tracking_workflow import summarize as summarize_two_modes

ROOT = Path(__file__).resolve().parents[2]
MODES = ('diagnostics', 'tracked')
ALL_MODES = (*MODES, 'batched')


def selected_modes(args):
    return ALL_MODES if getattr(args,'compare_batched_support',False) else MODES


def support_backend_for_mode(mode):
    return None if mode=='diagnostics' else ('batched' if mode=='batched' else 'reference')


def summarize(results):
    rows=summarize_two_modes(results)
    if 'batched' in results:
        candidate=summarize_two_modes(dict(diagnostics=results['diagnostics'],tracked=results['batched']))[-1]
        candidate['mode']='batched';rows.append(candidate)
    return rows


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_info():
    # Called by workers after importing both modes' dependencies. The controller
    # does not initialize JAX or a GPU context before launching fresh workers.
    from experiments.turbulence.run_tracked_pilot import source_files
    paths = source_files()+[Path(__file__), Path('experiments/wind_bubble/benchmark_online_analysis.py'),
        Path('experiments/wind_bubble/benchmark_tracking_workflow.py')]
    names = sorted({str(p.resolve().relative_to(ROOT)) for p in paths})
    return dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        sha256={name:file_hash(ROOT/name) for name in names})


def experiment_plan(args):
    return dict(num_cells=args.num_cells, num_analysis=args.num_analysis, t_end=args.t_end,
        pressure=args.pressure, cfl=args.cfl, seed=args.seed, driving_velocity=args.driving_velocity,
        dt_max=args.dt_max, periodic_analysis=True, mhd=False, winds=False,
        modes=list(selected_modes(args)), repeats=args.repeats, warmups_per_worker=1,
        in_memory_catalog_tracking=True, delayed_support=False, energy_integration=False)


def worker(args):
    import jax
    import numpy as np
    from astronomix import get_helper_data
    from experiments.turbulence.run_hydro_pilot import argument_parser as pilot_parser, build_problem, flow_summary, PilotWriter
    from experiments.turbulence.run_tracked_pilot import attach_tracker
    from experiments.turbulence.separate_evolution import HydroAdvance, evolve_events
    from experiments.wind_bubble.run_online_bubble import diagnostic_payload

    sources = source_info()
    if args.require_gpu and jax.default_backend() != 'gpu':
        raise RuntimeError('GPU required but unavailable.')
    if jax.default_backend() == 'gpu' and len(jax.devices()) != 1:
        raise RuntimeError('Select exactly one GPU with CUDA_VISIBLE_DEVICES.')
    setup = pilot_parser().parse_args([])
    for key in ('num_cells', 'num_analysis', 't_end', 'pressure', 'cfl', 'seed', 'driving_velocity', 'dt_max'):
        setattr(setup, key, getattr(args, key))
    begin = time.perf_counter()
    state, base, params, registry = build_problem(setup)
    helper = get_helper_data(base); centers = np.asarray(helper.geometric_centers)
    times = np.asarray(params.snapshot_timepoints)
    analysis_config = base._replace(return_snapshots=False, activate_snapshot_callback=False)
    jax.block_until_ready((state, params, helper))
    setup_seconds = time.perf_counter()-begin

    begin = time.perf_counter()
    engine = HydroAdvance(state, base, params, registry)
    jax.block_until_ready(engine.initial)
    hydro_prepare_compile_seconds = time.perf_counter()-begin

    def payload(physical):
        return (flow_summary(physical, base, params, registry),
            *diagnostic_payload(physical, analysis_config, registry, helper, sampling_quality=True, periodic=True),
            physical[registry.density_index, :, :, args.num_cells//2],
            physical[registry.pressure_index, :, :, args.num_cells//2])

    physical = engine.physical(engine.initial); jax.block_until_ready(physical)
    begin = time.perf_counter()
    analyze = jax.jit(payload).lower(physical).compile()
    analysis_compile_seconds = time.perf_counter()-begin

    def execute(directory):
        output = None; closed = False
        jax.block_until_ready(engine.initial)
        begin = time.perf_counter()
        try:
            directory.mkdir(parents=True, exist_ok=False)
            output = PilotWriter(directory/'products', centers, base.grid_spacing, periodic_box=tuple(base.box_size))
            if args.mode != 'diagnostics':
                attach_tracker(output,support_backend=support_backend_for_mode(args.mode))
            constructed = time.perf_counter()
            evolved = evolve_events(engine, times, consume=lambda t,s:output.receive(t, *analyze(s)))
            jax.block_until_ready(evolved.final_carry); jax.effects_barrier()
            integrated = time.perf_counter()
            output.close(); closed = True
            finished = time.perf_counter()
            # Health, state/carry transfers, hashes, byte scans and all product
            # comparisons are deliberately outside the measured workflow.
            np.testing.assert_allclose([r['time'] for r in output.flow], times, rtol=0, atol=1e-6)
            mass_error = max(abs(r['mass']/output.flow[0]['mass']-1) for r in output.flow)
            if mass_error > 1e-5 or output.flow[-1]['kinetic_energy'] <= 0:
                raise AssertionError('Unchanged periodic mass/driven-motion health check failed.')
            final = np.asarray(evolved.final_state)
            if not np.isfinite(final).all():
                raise AssertionError('Nonfinite final gas state.')
            driving_hashes = []
            for carry in evolved.driving_states:
                driving_hashes.append({name:hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
                    for name,value in [('ou_phases', carry.ou_phases), ('step', carry.step),
                        ('amplitude_adjustment', carry.amplitude_adjustment), ('key', jax.random.key_data(carry.key))]})
            products = directory/'products'
            primary_bytes = sum(p.stat().st_size for p in products.iterdir() if p.is_file())
            tracking_bytes = sum(p.stat().st_size for p in (products/'tracking').rglob('*') if p.is_file())
            return dict(total_workflow_seconds=finished-begin, construction_seconds=constructed-begin,
                integration_seconds=integrated-constructed, finalization_seconds=finished-integrated,
                events=len(output.flow), iterations=evolved.num_iterations,
                segment_iterations=evolved.segment_iterations, actual_times=evolved.time_points.tolist(),
                final_time=float(evolved.time_points[-1]), final_state_sha256=hashlib.sha256(final.tobytes()).hexdigest(),
                driving_state_sha256=driving_hashes, mass_max_relative_error=mass_error,
                primary_output_bytes=primary_bytes, tracking_output_bytes=tracking_bytes,
                output_payload_bytes=primary_bytes+tracking_bytes,
                group_observations=output.primary.tracking.groups if output.primary.tracking else None)
        finally:
            if output is not None and not closed:
                output.primary.close(success=False); output.close()

    with tempfile.TemporaryDirectory(prefix='warmup-', dir=args.output_dir) as temporary:
        warmup = execute(Path(temporary)/'trial')
    trials = []
    for index in range(args.repeats):
        gc.collect()
        trials.append(execute(args.output_dir/f'trial_{index:02d}'))
    if source_info() != sources:
        raise AssertionError('Sources changed while the worker was running.')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = dict(status='complete', mode=args.mode, source=sources, plan=experiment_plan(args),
        tracking_support_backend=support_backend_for_mode(args.mode),
        hostname=platform.node(), python=platform.python_version(), jax=jax.__version__, numpy=np.__version__,
        backend=jax.default_backend(), device_kinds=[d.device_kind for d in jax.devices()],
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        preallocate=os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'),
        num_cells=args.num_cells, num_analysis=args.num_analysis, t_end=args.t_end, requested_times=times.tolist(),
        setup_seconds=setup_seconds, hydro_prepare_compile_seconds=hydro_prepare_compile_seconds,
        analysis_compile_seconds=analysis_compile_seconds,
        compile_seconds=hydro_prepare_compile_seconds+analysis_compile_seconds,
        compiled_hydro_memory=planned_memory(engine.compiled), compiled_analysis_memory=planned_memory(analyze),
        worker_peak_host_rss_bytes=int(rss if sys.platform == 'darwin' else rss*1024),
        warmup=warmup, trials=trials)
    (args.output_dir/'result.json').write_text(json.dumps(result, indent=2)+'\n')


def worker_command(args, mode, directory):
    command = [sys.executable, '-m', 'experiments.turbulence.benchmark_tracking', '--worker', '--mode', mode]
    for flag in ('num_cells', 'num_analysis', 't_end', 'pressure', 'cfl', 'seed', 'driving_velocity', 'dt_max', 'repeats'):
        command.extend(['--'+flag.replace('_', '-'), str(getattr(args, flag))])
    command.extend(['--output-dir', str(directory)])
    if args.require_gpu:
        command.append('--require-gpu')
    if getattr(args,'compare_batched_support',False):
        command.append('--compare-batched-support')
    return command


def gpu_query_command(smi, visible):
    query = [smi, '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits']
    # Restrict queries to the selected physical GPU when possible; a broken
    # unrelated board should not flood the log or invalidate this measurement.
    if visible and ',' not in visible:
        query.extend(['-i', visible])
    return query


def launch(args, mode):
    directory = args.output_dir/mode; directory.mkdir()
    env = os.environ.copy(); env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    smi = shutil.which('nvidia-smi'); samples = []; errors = []
    begin = time.perf_counter()
    with (directory/'worker.log').open('w') as log:
        child = subprocess.Popen(worker_command(args, mode, directory), cwd=ROOT, env=env,
            stdout=log, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                if smi:
                    try:
                        query = subprocess.run(gpu_query_command(smi, env.get('CUDA_VISIBLE_DEVICES')),
                            capture_output=True, text=True, timeout=5, check=True)
                        amount = parse_gpu_rows(query.stdout, child.pid)
                        if amount is not None:
                            samples.append((time.perf_counter()-begin, amount))
                    except (OSError, subprocess.SubprocessError) as error:
                        errors.append(str(error))
                try:
                    child.wait(timeout=args.sample_interval)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            child.terminate()
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: child.kill(); child.wait()
            raise
    if child.returncode:
        raise RuntimeError(f'{mode} worker failed; inspect {directory/"worker.log"}')
    result = json.loads((directory/'result.json').read_text())
    result.update(process_wall_seconds=time.perf_counter()-begin,
        sampled_peak_gpu_process_mib=max((s[1] for s in samples), default=None),
        gpu_memory_samples=len(samples), gpu_query_errors=len(errors), first_gpu_query_error=errors[0] if errors else None,
        sample_interval_requested_seconds=args.sample_interval)
    with (directory/'gpu_memory_samples.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['elapsed_seconds', 'this_pid_memory_mib']); writer.writerows(samples)
    (directory/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def check_consistency(results):
    baseline = results['diagnostics']
    if not baseline['trials']:
        raise AssertionError('Require at least one measured repetition.')
    first = baseline['trials'][0]
    modes=tuple(baseline['plan']['modes'])
    if modes not in (MODES,ALL_MODES) or set(results)!=set(modes):
        raise AssertionError('Require every declared benchmark mode exactly once.')
    fields = ('source', 'plan', 'hostname', 'backend', 'device_kinds', 'cuda_visible_devices',
        'preallocate', 'python', 'jax', 'numpy', 'requested_times')
    for mode in modes:
        result = results[mode]
        if result['mode'] != mode or any(result[k] != baseline[k] for k in fields):
            raise AssertionError('Sources, experiment settings, hardware or environment differ.')
        if result.get('tracking_support_backend',None if mode=='diagnostics' else 'reference')!=support_backend_for_mode(mode):
            raise AssertionError('Worker tracking support backend differs from its declared mode.')
        if len(result['trials']) != baseline['plan']['repeats']:
            raise AssertionError('Measured repetition count differs.')
        for trial in [result['warmup']]+result['trials']:
            for key in ('final_state_sha256', 'driving_state_sha256', 'segment_iterations', 'iterations', 'actual_times'):
                if trial[key] != first[key]:
                    raise AssertionError('Warmup/trial gas state, driving carry, iterations or times differ: '+key)
            if (trial['events'] != baseline['num_analysis']
                    or not math.isclose(trial['final_time'], baseline['t_end'], rel_tol=0, abs_tol=1e-6)):
                raise AssertionError('Missing events or wrong final time.')
            if any(not math.isfinite(trial[k]) or trial[k] < 0 for k in
                    ('construction_seconds', 'integration_seconds', 'finalization_seconds', 'total_workflow_seconds')):
                raise AssertionError('Invalid timing.')
            if not math.isclose(trial['total_workflow_seconds'], sum(trial[k] for k in
                    ('construction_seconds', 'integration_seconds', 'finalization_seconds')), rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError('Workflow timing components do not sum to the total.')


def check_delta(actual, expected):
    from experiments.turbulence.check_periodic_streaming import reproduction_difference
    if actual.keys() != expected.keys():
        raise AssertionError('Tracking event schemas differ.')
    for key in actual.keys()-{'adjacent_records'}:
        if actual[key] != expected[key]:
            raise AssertionError('Tracking decisions/statistics differ: '+key)
    return reproduction_difference(actual['adjacent_records'], expected['adjacent_records'])


def compare_tracking(actual, expected, events):
    import numpy as np
    from experiments.turbulence.group_periodic import sorted_edges
    from experiments.turbulence.tracking_products import load_delta
    maximum = 0.
    for index in range(events):
        maximum = max(maximum, check_delta(load_delta(actual, index), load_delta(expected, index)))
        with np.load(actual/f'partition_{index:04d}.npz') as a, np.load(expected/f'partition_{index:04d}.npz') as b:
            if set(a.files) != set(b.files):
                raise AssertionError('Tracking partition schemas differ.')
            for key in a.files:
                aa,bb = (sorted_edges(a[key]), sorted_edges(b[key])) if key == 'edges' else (a[key], b[key])
                if not np.array_equal(aa, bb):
                    raise AssertionError('Tracking partitions differ: '+key)
    for name in ('group_history.csv', 'finish.json'):
        if (actual/name).read_bytes() != (expected/name).read_bytes():
            raise AssertionError('Tracking history/final counters differ.')
    return maximum


def check_product_events(directory, times):
    """Reject matching-but-incomplete product directories in both modes."""
    for prefix in ('surfaces', 'histograms', 'slice'):
        expected = {f'{prefix}_{i:04d}.npz' for i in range(len(times))}
        if {p.name for p in directory.glob(prefix+'_*.npz')} != expected:
            raise AssertionError('Primary event files are missing or extra: '+str(directory/prefix))
    for name in ('history.csv', 'flow_history.csv'):
        with (directory/name).open() as stream:
            actual = [float(row['time']) for row in csv.DictReader(stream)]
        if actual != times:
            raise AssertionError('Primary history event schedule differs: '+str(directory/name))


def verify(directory, results):
    import numpy as np
    from experiments.turbulence.audit_pilot_comparison import compare_saved
    from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory
    from experiments.turbulence.tracking_products import load_delta
    check_consistency(results)
    repeats = len(results['tracked']['trials']); primary_checks = []
    reference = 'diagnostics/trial_00/products'
    modes=tuple(results['diagnostics']['plan']['modes'])
    for mode in modes:
        for index in range(repeats):
            side = f'{mode}/trial_{index:02d}/products'
            check_product_events(directory/side, results[mode]['trials'][index]['actual_times'])
            if mode != 'diagnostics':
                meta = json.loads((directory/side/'tracking/metadata.json').read_text())
                if (meta['status'] != 'complete' or meta['input_catalogs_read_from_disk']
                        or meta['events'] != results[mode]['num_analysis']
                        or meta['group_observations'] != results[mode]['trials'][index]['group_observations']
                        or meta.get('support_backend','reference') != support_backend_for_mode(mode)):
                    raise AssertionError('Tracking metadata does not describe complete in-memory tracking.')
            if side == reference: continue
            report = compare_saved(directory, actual_side=side, reference_side=reference)
            if not report['summary']['saved_products_pass_strict_policy']:
                raise AssertionError('Primary product comparison failed: '+side)
            primary_checks.append(dict(side=side, fields=report['summary']['compared_fields'],
                exact_fields=sum(r['exact'] for r in report['comparisons'])))
    first = directory/'tracked/trial_00/products'; events = results['tracked']['num_analysis']
    maximum = 0.
    for mode in modes:
        if mode=='diagnostics':continue
        for index in range(repeats):
            if mode=='tracked' and index==0:continue
            maximum=max(maximum,compare_tracking(directory/mode/f'trial_{index:02d}/products/tracking',
                first/'tracking',events))
    tracker = PeriodicStreamingShockHistory(support_backend='reference')
    for index in range(events):
        with np.load(first/f'surfaces_{index:04d}.npz', allow_pickle=False) as archive:
            delta = tracker.push({key:archive[key].copy() for key in archive.files})
        partition = delta.pop('partition')
        maximum = max(maximum, check_delta(delta, load_delta(first/'tracking', index)))
        with np.load(first/'tracking'/f'partition_{index:04d}.npz') as saved:
            from experiments.turbulence.group_periodic import sorted_edges
            if set(saved.files) != set(partition)|{'time'} or float(saved['time']) != delta['time']:
                raise AssertionError('Saved-catalog replay partition schema/time differs.')
            for key, values in partition.items():
                aa, bb = (sorted_edges(values), sorted_edges(saved[key])) if key == 'edges' else (values, saved[key])
                if not np.array_equal(aa, bb):
                    raise AssertionError('Saved-catalog replay partitions differ.')
    if tracker.finish() != json.loads((first/'tracking/finish.json').read_text()):
        raise AssertionError('Saved-catalog replay final counters differ.')
    paths = []
    for mode in modes:
        for index in range(repeats):
            paths.extend(p for p in (directory/mode/f'trial_{index:02d}/products').rglob('*') if p.is_file())
        paths.extend([directory/mode/'result.json', directory/mode/'gpu_memory_samples.csv'])
    return dict(passed=True, compared_trials=repeats, primary_products_match=True, primary_comparisons=primary_checks,
        all_final_state_hashes_exact=True, all_driving_carry_hashes_exact=True, warmup_hashes_also_checked=True,
        segment_iterations_exact=True, repeated_tracking_products_match=True, tracking_saved_replay_match=True,
        compared_replay_events=events, maximum_candidate_score_roundoff=maximum, reproduction_score_atol=1e-12,
        scalar_rtol=1e-6, scalar_atol=1e-8, physical_identity_established=False,
        support_backends_compared={mode:support_backend_for_mode(mode) for mode in modes},
        batched_tracking_matches_reference=True if 'batched' in modes else None,
        input_sha256={str(p.relative_to(directory)):file_hash(p) for p in sorted(paths)})


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-cells', type=int, choices=(16,32,64), default=32)
    parser.add_argument('--num-analysis', type=int, default=81)
    parser.add_argument('--t-end', type=float, default=.5)
    parser.add_argument('--pressure', type=float, default=.5)
    parser.add_argument('--cfl', type=float, default=.4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--driving-velocity', type=float, default=2.)
    parser.add_argument('--dt-max', type=float, default=.005)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--sample-interval', type=float, default=.2)
    parser.add_argument('--require-gpu', action='store_true')
    parser.add_argument('--compare-batched-support',action='store_true',
        help='Add a third fresh worker using batched support, checked against reference tracking.')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--mode', choices=ALL_MODES, help=argparse.SUPPRESS)
    return parser


def main():
    parser = argument_parser(); args = parser.parse_args()
    if (args.num_analysis < 3 or args.repeats < 1 or not 0 < args.cfl <= 1
            or any(not math.isfinite(v) or v <= 0 for v in
                (args.t_end, args.pressure, args.cfl, args.driving_velocity, args.dt_max, args.sample_interval))):
        parser.error('Require >=3 events, >=1 repeat, finite positive parameters and CFL <=1.')
    args.output_dir = args.output_dir.resolve()
    if args.preflight_only:
        print(json.dumps(experiment_plan(args), indent=2)); return
    if args.worker:
        if args.mode is None: parser.error('--worker requires --mode')
        if args.mode not in selected_modes(args):parser.error('Batched worker requires --compare-batched-support.')
        worker(args); return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    payload = dict(status='running', plan=experiment_plan(args), mode_order=list(selected_modes(args)))
    path = args.output_dir/'benchmark.json'
    try:
        results = {}
        for mode in selected_modes(args):
            print(f'Benchmarking {mode} in a fresh process: compile, one warmup, {args.repeats} measured runs...', flush=True)
            payload['current_mode'] = mode; path.write_text(json.dumps(payload, indent=2)+'\n')
            results[mode] = launch(args, mode)
        for name, expected in results['diagnostics']['source']['sha256'].items():
            if file_hash(ROOT/name) != expected: raise AssertionError('Benchmark source changed: '+name)
        print('Checking gas/driving hashes, primary products and tracking replay outside timings...', flush=True)
        verification = verify(args.output_dir, results)
        rows = summarize(results)
        with (args.output_dir/'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        payload.update(status='complete', modes=results, verification=verification, summary=rows,
            timing_scope='Construction + synchronized hydro/analysis/host reduction/tracking/output + close. Problem setup, explicit preparation/compilation, warmup, final hashes, byte scans and verification excluded.',
            memory_scope='Whole-worker host RSS and sampled exact-PID GPU allocations including compilation, warmup and caches. Sampled GPU peaks are lower bounds; not tracker-array sizes.',
            output_scope='Primary histories, histograms, sparse catalogs and density/pressure slices; tracked mode also writes tracking metadata, candidate records, partitions and group histories. No full gas snapshots; worker/benchmark logs and reports excluded.',
            limitations='Fixed mode order, shared machine, cached filesystem without fsync. Same geometric model replay, not independent physical identity or general scaling validation.')
        if 'batched' in results:
            payload['batched_workflow_speedup_vs_reference']=rows[1]['median_workflow_seconds']/rows[2]['median_workflow_seconds']
        path.write_text(json.dumps(payload, indent=2)+'\n')
        for row in rows:
            print(f"{row['mode']}: median={row['median_workflow_seconds']:.3f}s; output={row['median_output_payload_bytes']} bytes; sampled GPU peak={row['sampled_peak_gpu_process_mib']}", flush=True)
        print('Results:', args.output_dir, flush=True)
    except BaseException as error:
        payload.update(status='failed', error=str(error)); path.write_text(json.dumps(payload, indent=2)+'\n'); raise


if __name__ == '__main__':
    main()
