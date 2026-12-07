"""One final-configuration benchmark: diagnostics versus live tracking/energy.

Fresh sequential workers; compilation and one warmup are excluded. Health,
hashes, primary-product comparisons and reference replay occur outside timings.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from experiments.turbulence.benchmark_tracking import gpu_query_command
from experiments.wind_bubble.benchmark_online_analysis import parse_gpu_rows, planned_memory

ROOT=Path(__file__).resolve().parents[2]
MODES=('diagnostics','tracked')
SCALARS=('num_cells','num_analysis','t_end','pressure','cfl','seed','driving_velocity','dt_max',
         'wind_radius','wind_mass_rate','wind_velocity')
LISTS=('source_start_times','source_strengths')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_info(budget_reference=None):
    from experiments.turbulence.run_four_wind_pilot import source_files
    paths=source_files()+[Path(__file__),Path('experiments/turbulence/benchmark_tracking.py'),
                        Path('experiments/wind_bubble/benchmark_online_analysis.py')]
    fingerprints = {str(p.resolve().relative_to(ROOT)):sha(p) for p in paths}
    if budget_reference is not None:
        fingerprints[str(Path(budget_reference).resolve())] = sha(budget_reference)
    return fingerprints


def tracking_memory_summary(directory, events):
    """Saved small event records describe retained geometry, not query scratch."""
    from experiments.turbulence.tracking_products import load_delta
    maximum_samples = 0; maximum_geometry = 0
    for event in range(events):
        delta = load_delta(directory, event)
        maximum_samples = max(maximum_samples, delta['accounting']['detected_samples'])
        maximum_geometry = max(maximum_geometry, delta['footprint']['max_processing_geometry_bytes'])
    return dict(maximum_surface_samples=maximum_samples,
        maximum_retained_processing_geometry_bytes=maximum_geometry,
        scope='Tracker-owned catalog arrays only; excludes KD trees, neighbor arrays, grouping edges and executable buffers. '
              'Use observed host/GPU process peaks for the full memory check.')


def worker(args):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from astronomix import get_helper_data
    from astronomix._modules._stellar_wind.stellar_wind_options import WindConfig
    from experiments.turbulence.run_four_wind_pilot import argument_parser as pilot_parser
    from experiments.turbulence.four_wind_setup import build_problem, centered_mass, source_history
    from experiments.turbulence.four_wind_integration import FourWindHydroAdvance, FourWindPilotWriter
    from experiments.turbulence.separate_evolution import evolve_events
    from experiments.turbulence.run_hydro_pilot import flow_summary
    from experiments.wind_bubble.run_online_bubble import diagnostic_payload
    fingerprints=source_info(args.match_source_budget)
    if args.require_gpu and jax.default_backend()!='gpu': raise RuntimeError('GPU required.')
    if jax.default_backend()=='gpu' and len(jax.devices())!=1: raise RuntimeError('Select exactly one GPU.')
    setup=pilot_parser().parse_args([])
    for key in (*SCALARS,*LISTS): setattr(setup,key,getattr(args,key))
    setup.match_source_budget = args.match_source_budget
    state,base,params,registry,centers,budget=build_problem(setup)
    times=np.asarray(params.snapshot_timepoints)
    jax.block_until_ready(state)
    begin=time.perf_counter();engine=FourWindHydroAdvance(state,base,params,registry)
    hydro_compile=time.perf_counter()-begin
    memory = dict(compiled_hydro=planned_memory(engine.compiled),
        physical_gas_bytes=int(state.size*state.dtype.itemsize),
        initial_loop_carry_bytes=sum(int(a.size*a.dtype.itemsize) for a in jax.tree.leaves(engine.initial)),
        estimate_scope='Separate compiler buffer plans, not a process peak or a guarantee of fit. '
                       'Both executables, loop carries, diagnostics and host query arrays can coexist.')
    (args.output_dir/'compiled_memory.json').write_text(json.dumps(memory,indent=2)+'\n')
    config=base._replace(wind_config=WindConfig(),return_snapshots=False,activate_snapshot_callback=False)
    helper=get_helper_data(config);indices=(int(.375*args.num_cells),int(.625*args.num_cells))
    def payload(physical):
        flow=physical[jnp.asarray([registry.density_index,registry.pressure_index,*tuple(registry.velocity_index)])]
        planes=jnp.stack([flow[:,:,:,i] for i in indices]+[flow[:,:,i,:] for i in indices])
        metrics=flow_summary(physical,base,params,registry).at[0].set(centered_mass(physical[registry.density_index],base.grid_spacing))
        return (metrics,*diagnostic_payload(physical,config,registry,helper,sampling_quality=True,periodic=True),
                physical[registry.density_index,:,:,args.num_cells//2],physical[registry.pressure_index,:,:,args.num_cells//2],planes)
    begin=time.perf_counter();analyze=jax.jit(payload).lower(engine.physical(engine.initial)).compile()
    analysis_compile=time.perf_counter()-begin
    memory['compiled_analysis'] = planned_memory(analyze)
    (args.output_dir/'compiled_memory.json').write_text(json.dumps(memory,indent=2)+'\n')
    def execute(directory):
        output=None;complete=False
        jax.block_until_ready(engine.initial);begin=time.perf_counter()
        try:
            directory.mkdir()
            output=FourWindPilotWriter(directory/'products',centers,float(base.grid_spacing),tuple(base.box_size),
                base.wind_config.source_positions,args.wind_radius,base.wind_config.source_start_times,
                base.wind_config.source_strengths,track=args.mode=='tracked',support_backend='batched')
            constructed=time.perf_counter()
            evolved=evolve_events(engine,times,consume=lambda t,s:output.receive(t,*analyze(s)))
            jax.block_until_ready(evolved.final_carry);jax.effects_barrier();integrated=time.perf_counter()
            output.close();complete=True;finished=time.perf_counter()
            # Everything below is outside the measured workflow.
            np.testing.assert_array_equal([r['time'] for r in output.flow],times)
            ledger=source_history(times,base.wind_config.source_start_times,budget['discrete_mass_rates'],
                                  budget['prescribed_discrete_mechanical_powers'],output.flow[0]['mass'])
            error=max(abs(r['mass']-s['expected_mass'])/output.flow[0]['mass'] for r,s in zip(output.flow,ledger))
            if error>1e-5 or output.flow[-1]['kinetic_energy']<=0: raise AssertionError('Flow/mass health failed.')
            final=np.asarray(evolved.final_state)
            if not np.isfinite(final).all(): raise AssertionError('Nonfinite final state.')
            driving=[]
            for carry in evolved.driving_states:
                driving.append([hashlib.sha256(np.asarray(a).tobytes()).hexdigest() for a in
                    (carry.ou_phases,carry.step,carry.amplitude_adjustment,jax.random.key_data(carry.key))])
            primary=sum(p.stat().st_size for p in (directory/'products').iterdir() if p.is_file())
            tracking=sum(p.stat().st_size for p in (directory/'products/tracking').rglob('*') if p.is_file())
            return dict(total_workflow_seconds=finished-begin,construction_seconds=constructed-begin,
                integration_seconds=integrated-constructed,finalization_seconds=finished-integrated,
                final_state_sha256=hashlib.sha256(final.tobytes()).hexdigest(),driving_sha256=driving,
                segment_iterations=evolved.segment_iterations,actual_times=evolved.time_points.tolist(),
                mass_max_relative_error=float(error),primary_output_bytes=primary,tracking_output_bytes=tracking,
                output_payload_bytes=primary+tracking)
        finally:
            if output is not None and not complete: output.primary.close(success=False);output.close()
    warmup = None; trials = []
    if args.memory_check:
        # Evolve through the complete requested schedule. An empty initial
        # catalog alone cannot expose the later tracking/neighbor-memory peak.
        print('Memory probe: one complete tracked workflow; no warmup or timing benchmark.',flush=True)
        trials.append(execute(args.output_dir/'memory_probe'))
        memory['tracking_geometry'] = tracking_memory_summary(
            args.output_dir/'memory_probe/products/tracking', len(times))
    else:
        with tempfile.TemporaryDirectory(prefix='warmup-',dir=args.output_dir) as temporary:
            warmup=execute(Path(temporary)/'trial')
        for i in range(args.repeats):
            gc.collect();trials.append(execute(args.output_dir/f'trial_{i:02d}'))
    if source_info(args.match_source_budget)!=fingerprints: raise AssertionError('Source changed during worker execution.')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result=dict(status='complete',mode=args.mode,backend=jax.default_backend(),hostname=platform.node(),
        devices=[d.device_kind for d in jax.devices()],jax=jax.__version__,python=platform.python_version(),
        source_sha256=fingerprints,settings={k:getattr(args,k) for k in (*SCALARS,*LISTS)},
        matched_source_budget=str(args.match_source_budget) if args.match_source_budget else None,
        discrete_source_budget=budget,compiled_memory=memory,memory_probe_only=args.memory_check,
        warmup=warmup,trials=trials,compile_seconds=hydro_compile+analysis_compile,
        hydro_prepare_compile_seconds=hydro_compile,analysis_compile_seconds=analysis_compile,
        worker_peak_host_rss_bytes=int(rss if sys.platform=='darwin' else rss*1024))
    (args.output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n')


def worker_command(args, mode, directory):
    """Forward the complete physical setup into the isolated worker."""
    command=[sys.executable,'-m','experiments.turbulence.benchmark_four_wind','--worker','--mode',mode]
    for key in (*SCALARS,'repeats'):
        command.extend(['--'+key.replace('_','-'),str(getattr(args,key))])
    for key in LISTS:command.extend(['--'+key.replace('_','-'),*map(str,getattr(args,key))])
    command.extend(['--output-dir',str(directory)])
    if args.require_gpu:command.append('--require-gpu')
    if args.match_source_budget is not None:
        command.extend(['--match-source-budget',str(args.match_source_budget.resolve())])
    if args.memory_check:command.append('--memory-check')
    return command


def launch(args,mode):
    directory=args.output_dir/mode;directory.mkdir()
    command = worker_command(args, mode, directory)
    env=os.environ.copy();env['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    samples=[];errors=[];smi=shutil.which('nvidia-smi');begin=time.perf_counter()
    with (directory/'worker.log').open('w') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                if smi:
                    try:
                        query=subprocess.run(gpu_query_command(smi,env.get('CUDA_VISIBLE_DEVICES')),capture_output=True,text=True,timeout=5,check=True)
                        value=parse_gpu_rows(query.stdout,child.pid)
                        if value is not None:samples.append([time.perf_counter()-begin,value])
                    except (OSError,subprocess.SubprocessError) as error:errors.append(str(error))
                try:child.wait(timeout=.1)
                except subprocess.TimeoutExpired:pass
        except BaseException:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
    samples_path = directory/'gpu_memory_samples.csv'
    with samples_path.open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow(['elapsed_seconds','this_pid_memory_mib']);w.writerows(samples)
    if child.returncode:
        failure=dict(status='failed',mode=mode,returncode=child.returncode,
            process_wall_seconds=time.perf_counter()-begin,
            sampled_peak_gpu_process_mib=max((s[1] for s in samples),default=None),
            gpu_query_errors=len(errors),worker_log=str(directory/'worker.log'))
        (directory/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        raise RuntimeError('Worker failed; preserved failure and memory samples: '+str(directory/'worker.log'))
    result=json.loads((directory/'result.json').read_text())
    result.update(process_wall_seconds=time.perf_counter()-begin,
        sampled_peak_gpu_process_mib=max((s[1] for s in samples),default=None),gpu_query_errors=len(errors),
        memory_scope='Whole-worker peak including compile/warmup; GPU samples are lower bounds.')
    (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def verify(root,results):
    import numpy as np
    from experiments.turbulence.audit_pilot_comparison import compare_saved
    from experiments.turbulence.four_wind_integration import FourWindHistory,validate_four_wind_catalog
    from experiments.turbulence.check_periodic_streaming import reproduction_difference
    from experiments.turbulence.periodic_group_energy import PeriodicEnergyAccumulator,check_energy_sequence
    from experiments.turbulence.periodic_group_power import group_measurements
    from experiments.turbulence.review_periodic_power import load_catalog,compare_measurements
    from experiments.turbulence.tracking_products import load_delta
    from experiments.turbulence.wind_energy_products import load_energy_event
    baseline=results['diagnostics'];first=baseline['trials'][0]
    for mode in MODES:
        r=results[mode]
        if r['status']!='complete' or r['mode']!=mode:raise AssertionError('Incomplete or mislabeled worker.')
        for key in ('settings','source_sha256','hostname','backend','devices','jax','python',
                    'matched_source_budget','discrete_source_budget'):
            if r[key]!=baseline[key]:raise AssertionError('Worker configuration/source/hardware differs: '+key)
        if len(r['trials'])!=len(baseline['trials']):raise AssertionError('Repeat counts differ.')
        for trial in [r['warmup'],*r['trials']]:
            for key in ('final_state_sha256','driving_sha256','segment_iterations','actual_times'):
                if trial[key]!=first[key]:raise AssertionError('Gas/driving/schedule reproducibility failed: '+key)
    maximum_roundoff=0.;group_observations=0
    for trial in range(len(baseline['trials'])):
        reference=f'diagnostics/trial_{trial:02d}/products';actual=f'tracked/trial_{trial:02d}/products'
        report=compare_saved(root,actual_side=actual,reference_side=reference)
        if not report['summary']['saved_products_pass_strict_policy']:raise AssertionError('Primary products differ.')
        if trial and not compare_saved(root,actual_side=reference,reference_side='diagnostics/trial_00/products')['summary']['saved_products_pass_strict_policy']:
            raise AssertionError('Repeated primary products differ.')
        left=sorted((root/actual).glob('source_planes_*.npz'));right=sorted((root/reference).glob('source_planes_*.npz'))
        if len(left)!=len(first['actual_times']) or len(right)!=len(left):raise AssertionError('Source plane count differs.')
        history=FourWindHistory(support_backend='reference');accumulator=PeriodicEnergyAccumulator()
        sequence=[];deltas=[]
        for event,(a,b) in enumerate(zip(left,right)):
            with np.load(a) as aa,np.load(b) as bb:
                if set(aa.files)!=set(bb.files):raise AssertionError('Source plane schema differs.')
                for key in aa.files:np.testing.assert_array_equal(aa[key],bb[key])
            catalog=load_catalog(root/actual/f'surfaces_{event:04d}.npz');validate_four_wind_catalog(catalog)
            delta=history.push(catalog);partition=delta.pop('partition')
            directory=root/actual/'tracking';saved=load_delta(directory,event)
            for key in delta.keys()-{'adjacent_records'}:
                if delta[key]!=saved[key]:raise AssertionError('Reference tracking decisions/statistics differ.')
            maximum_roundoff=max(maximum_roundoff,reproduction_difference(delta['adjacent_records'],saved['adjacent_records']))
            with np.load(directory/f'partition_{event:04d}.npz') as data:
                np.testing.assert_array_equal(partition['labels'],data['labels'])
            measured=group_measurements(catalog,partition['labels'],saved['nodes'])
            for row in measured:row.update(event=event,time=saved['time'])
            rows=load_energy_event(directory/'energy',event)
            compare_measurements(rows,accumulator.push(measured,saved),exact=True)
            if trial:
                original=root/'tracked/trial_00/products/tracking'
                compare_measurements(rows,load_energy_event(original/'energy',event),exact=True)
                previous=load_delta(original,event)
                if previous!=saved:raise AssertionError('Repeated tracking products differ.')
            sequence.append(rows);deltas.append(saved);group_observations+=len(saved['nodes'])
        history.finish();check_energy_sequence(sequence,deltas)
    return dict(passed=True,compared_trials=len(baseline['trials']),all_final_gas_hashes_exact=True,
        driving_hashes_and_iterations_exact=True,warmup_hashes_also_checked=True,primary_products_match=True,
        repeated_tracking_and_energy_records_exact=True,reference_tracking_and_power_energy_match=True,
        reference_candidate_score_max_absolute_difference=maximum_roundoff,
        compared_group_observations_across_trials=group_observations,verification_outside_timings=True,
        scope='Execution and reference-model consistency, not physical identity, completeness or gas-energy validation.')


def argument_parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key,kind,default in (('num_cells',int,32),('num_analysis',int,73),('t_end',float,.45),('pressure',float,.5),
        ('cfl',float,.4),('seed',int,42),('driving_velocity',float,2.),('dt_max',float,.005),
        ('wind_radius',float,.0625),('wind_mass_rate',float,.1),('wind_velocity',float,10.)):
        p.add_argument('--'+key.replace('_','-'),type=kind,default=default)
    p.add_argument('--source-start-times',type=float,nargs=4,default=[.25,.27,.29,.31])
    p.add_argument('--source-strengths',type=float,nargs=4,default=[1.5,1.,.75,.75])
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--require-gpu',action='store_true')
    p.add_argument('--match-source-budget',type=Path,
                   help='Match the prescribed discrete source rates of an accepted application metadata file.')
    p.add_argument('--memory-check',action='store_true',
                   help='One full tracked workflow in a fresh worker, with compiler plans and observed memory; no benchmark.')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--mode',choices=MODES,help=argparse.SUPPRESS)
    return p


def main():
    p = argument_parser(); args=p.parse_args()
    if args.repeats<1:p.error('Require at least one measured repetition.')
    if args.worker:worker(args);return
    args.output_dir=args.output_dir.resolve();args.output_dir.mkdir(parents=True,exist_ok=False)
    if args.memory_check:
        print('Checking memory through the full tracked schedule in a fresh worker...',flush=True)
        try:
            result=launch(args,'tracked')
        except RuntimeError:
            failure_path = args.output_dir/'tracked/failure.json'
            failure = json.loads(failure_path.read_text()) if failure_path.exists() else dict(status='failed')
            failure.update(memory_probe_only=True,
                scope='Memory probe failed. Inspect the worker log and available compiler plans; no fit or timing claim.')
            (args.output_dir/'memory_check.json').write_text(json.dumps(failure,indent=2)+'\n')
            raise
        result.update(status='memory_probe_complete',
            scope='One full tracked run and flow/source-mass health checks. No warmup, median timing, '
                  'online/offline comparison or physical correctness claim. GPU peak is sampled; '
                  'host peak includes compilation. Inspect memory before a three-trial benchmark.')
        (args.output_dir/'memory_check.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({key:result[key] for key in ('status','compiled_memory',
            'sampled_peak_gpu_process_mib','worker_peak_host_rss_bytes','discrete_source_budget','scope')},indent=2))
        return
    results={}
    for mode in MODES:
        print(f'{mode}: fresh worker, compile, one warmup, {args.repeats} measured runs.',flush=True)
        results[mode]=launch(args,mode)
    print('Verifying gas/driving hashes, primary products and reference tracking/energy outside timings...',flush=True)
    checks=verify(args.output_dir,results);rows=[]
    for path,expected in results['diagnostics']['source_sha256'].items():
        if sha(ROOT/path)!=expected:raise AssertionError('Source changed before final verification: '+path)
    base=statistics.median(r['total_workflow_seconds'] for r in results['diagnostics']['trials'])
    for mode,result in results.items():
        durations=[r['total_workflow_seconds'] for r in result['trials']];median=statistics.median(durations)
        rows.append(dict(mode=mode,repeats=args.repeats,median_workflow_seconds=median,min_workflow_seconds=min(durations),
            max_workflow_seconds=max(durations),overhead_vs_diagnostics_percent=100*(median/base-1),
            compile_seconds=result['compile_seconds'],median_output_payload_bytes=statistics.median(r['output_payload_bytes'] for r in result['trials']),
            sampled_peak_gpu_process_mib=result['sampled_peak_gpu_process_mib'],worker_peak_host_rss_bytes=result['worker_peak_host_rss_bytes']))
    with (args.output_dir/'summary.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report=dict(status='complete',results=results,verification=checks,
        timing_scope='Full writer/integration/analyzer/host-product/close workflow; compile and one warmup excluded; no fsync.',
        output_scope='Per-trial compact products and tracking/energy files; logs, benchmark reports and deleted warmup products excluded.',
        limitation='Fixed order on a shared machine; tested configuration only. Memory covers compile and warmup; GPU sampling can miss brief peaks.')
    (args.output_dir/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(rows,indent=2));print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
