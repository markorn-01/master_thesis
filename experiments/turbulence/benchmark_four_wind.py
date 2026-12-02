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
from experiments.wind_bubble.benchmark_online_analysis import parse_gpu_rows

ROOT=Path(__file__).resolve().parents[2]
MODES=('diagnostics','tracked')
SCALARS=('num_cells','num_analysis','t_end','pressure','cfl','seed','driving_velocity','dt_max',
         'wind_radius','wind_mass_rate','wind_velocity')
LISTS=('source_start_times','source_strengths')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_info():
    from experiments.turbulence.run_four_wind_pilot import source_files
    paths=source_files()+[Path(__file__),Path('experiments/turbulence/benchmark_tracking.py'),
                        Path('experiments/wind_bubble/benchmark_online_analysis.py')]
    return {str(p.resolve().relative_to(ROOT)):sha(p) for p in paths}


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
    fingerprints=source_info()
    if args.require_gpu and jax.default_backend()!='gpu': raise RuntimeError('GPU required.')
    if jax.default_backend()=='gpu' and len(jax.devices())!=1: raise RuntimeError('Select exactly one GPU.')
    setup=pilot_parser().parse_args([])
    for key in (*SCALARS,*LISTS): setattr(setup,key,getattr(args,key))
    state,base,params,registry,centers,budget=build_problem(setup)
    times=np.asarray(params.snapshot_timepoints)
    jax.block_until_ready(state)
    begin=time.perf_counter();engine=FourWindHydroAdvance(state,base,params,registry)
    hydro_compile=time.perf_counter()-begin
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
    with tempfile.TemporaryDirectory(prefix='warmup-',dir=args.output_dir) as temporary:
        warmup=execute(Path(temporary)/'trial')
    trials=[]
    for i in range(args.repeats):
        gc.collect();trials.append(execute(args.output_dir/f'trial_{i:02d}'))
    if source_info()!=fingerprints: raise AssertionError('Source changed during worker execution.')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result=dict(status='complete',mode=args.mode,backend=jax.default_backend(),hostname=platform.node(),
        devices=[d.device_kind for d in jax.devices()],jax=jax.__version__,python=platform.python_version(),
        source_sha256=fingerprints,settings={k:getattr(args,k) for k in (*SCALARS,*LISTS)},
        warmup=warmup,trials=trials,compile_seconds=hydro_compile+analysis_compile,
        hydro_prepare_compile_seconds=hydro_compile,analysis_compile_seconds=analysis_compile,
        worker_peak_host_rss_bytes=int(rss if sys.platform=='darwin' else rss*1024))
    (args.output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n')


def launch(args,mode):
    directory=args.output_dir/mode;directory.mkdir()
    command=[sys.executable,'-m','experiments.turbulence.benchmark_four_wind','--worker','--mode',mode]
    for key in (*SCALARS,'repeats'):
        command.extend(['--'+key.replace('_','-'),str(getattr(args,key))])
    for key in LISTS:command.extend(['--'+key.replace('_','-'),*map(str,getattr(args,key))])
    command.extend(['--output-dir',str(directory)])
    if args.require_gpu:command.append('--require-gpu')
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
    if child.returncode:raise RuntimeError('Worker failed: '+str(directory/'worker.log'))
    result=json.loads((directory/'result.json').read_text())
    result.update(process_wall_seconds=time.perf_counter()-begin,
        sampled_peak_gpu_process_mib=max((s[1] for s in samples),default=None),gpu_query_errors=len(errors),
        memory_scope='Whole-worker peak including compile/warmup; GPU samples are lower bounds.')
    with (directory/'gpu_memory_samples.csv').open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow(['elapsed_seconds','this_pid_memory_mib']);w.writerows(samples)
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
        for key in ('settings','source_sha256','hostname','backend','devices','jax','python'):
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,kind,default in (('num_cells',int,32),('num_analysis',int,73),('t_end',float,.45),('pressure',float,.5),
        ('cfl',float,.4),('seed',int,42),('driving_velocity',float,2.),('dt_max',float,.005),
        ('wind_radius',float,.0625),('wind_mass_rate',float,.1),('wind_velocity',float,10.)):
        p.add_argument('--'+key.replace('_','-'),type=kind,default=default)
    p.add_argument('--source-start-times',type=float,nargs=4,default=[.25,.27,.29,.31])
    p.add_argument('--source-strengths',type=float,nargs=4,default=[1.5,1.,.75,.75])
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--require-gpu',action='store_true')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--mode',choices=MODES,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.repeats<1:p.error('Require at least one measured repetition.')
    if args.worker:worker(args);return
    args.output_dir=args.output_dir.resolve();args.output_dir.mkdir(parents=True,exist_ok=False)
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
