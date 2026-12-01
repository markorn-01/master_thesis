"""Hydro-only turbulence pilot with analysis outside the hydro executable.

This is an opt-in execution candidate. It preserves the existing physics and
strict policy, but changes host dispatch to one hydro call per analysis interval.
"""
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import jax
import numpy as np

from astronomix import get_helper_data
from astronomix._modules._turbulence_driving import turnover_time,update_interval
from experiments.turbulence.run_hydro_pilot import (
    argument_parser as base_argument_parser,build_problem,flow_summary,PilotWriter)
from experiments.wind_bubble.run_online_bubble import diagnostic_payload
from experiments.turbulence.separate_evolution import HydroAdvance,evolve_events,compare_driving_histories
from experiments.turbulence.verification import compact_verification,full_verification


def run(args):
    if args.trace_evolution or args.hydro_driving_barrier:
        raise ValueError('Separated execution does not use the step observer or barrier candidate.')
    state,base,params,registry=build_problem(args)
    periodic=bool(getattr(args,'periodic_analysis',False))
    if periodic and args.num_cells<16:
        raise ValueError('Periodic analysis needs at least 16 cells per axis.')
    if args.require_gpu and jax.default_backend()!='gpu':
        raise RuntimeError('A GPU was required but JAX selected another backend.')
    times=np.asarray(params.snapshot_timepoints)
    plan=dict(execution='separate_compiled_hydro_and_analysis',num_cells=args.num_cells,
        upstream_commit='09ca814980ec1f170f94febbfcd577b06ae762d3',
        requested_times=times.tolist(),t_end=args.t_end,configured_dt_max=args.dt_max,cfl=float(params.C_cfl),
        seed=args.seed,initial_pressure=args.pressure,driving_velocity=args.driving_velocity,
        driving_wave_number=float(params.turbulence_driving_params.k_driving),
        turnover_time=float(turnover_time(base.turbulence_driving_config,params.turbulence_driving_params)),
        pattern_update_interval=float(update_interval(base.turbulence_driving_config,params.turbulence_driving_params)),
        equation_of_state='adiabatic_ideal_gas',
        gamma=5/3,mhd=False,winds=False,boundary='periodic',
        same_hydro_executable_reused=True,driving_carry_preserved=True,
        validation_step_trace=False,hydro_driving_barrier=False,
        verification_only_full_state_capture=args.audit_verification,
        stationary_turbulence_established=False,group_tracking_enabled=False,
        periodic_analysis=periodic,analysis_halo_cells=16 if periodic else 0,
        shock_boundary_scope=('Opt-in wrapped halo, cropped primary diagnostics and canonical periodic catalogs; no periodic tracking.'
                              if periodic else 'Existing nonwrapping finder; complete periodic shock detection is not established.'),
        boundary_clearance_meaning='Distance to the coordinate cut, not a physical wall.' if periodic else 'Native array-edge clearance.',
        dt_max_scope='Existing unsplit CFL branch does not enforce configured dt_max; driving/CFL/event limits remain.')
    if args.preflight_only:
        print(json.dumps(plan,indent=2));return plan
    args.output_dir.mkdir(parents=True,exist_ok=False)
    sources=[Path(__file__),Path('experiments/turbulence/separate_evolution.py'),Path('experiments/shock/periodic.py'),
        Path('experiments/turbulence/run_hydro_pilot.py'),Path('experiments/turbulence/verification.py'),
        Path('experiments/turbulence/audit_pilot_comparison.py'),
        Path('astronomix/time_stepping/time_integration.py'),Path('astronomix/time_stepping/_time_loop.py'),
        Path('astronomix/_finite_volume/_timestep_estimation/_timestep_estimator.py'),
        Path('astronomix/option_classes/simulation_config.py'),Path('astronomix/option_classes/simulation_params.py'),
        Path('experiments/shock/analyze_state.py'),Path('experiments/wind_bubble/run_online_bubble.py'),
        Path('experiments/wind_bubble/run_two_bubbles.py'),Path('experiments/wind_bubble/sparse_surfaces.py'),
        *Path('astronomix/_modules/_turbulence_driving').glob('*'),
        *Path('astronomix/_physics_modules/_shock_finder').glob('*.py')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()}
    metadata=dict(plan,status='running',backend=jax.default_backend(),jax=jax.__version__,
        python=platform.python_version(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_sha256=hashes)
    meta_path=args.output_dir/'metadata.json'
    meta_path.write_text(json.dumps(metadata,indent=2)+'\n')
    writers=[]
    try:
        engine=HydroAdvance(state,base,params,registry)
        helper=get_helper_data(base)
        centers=np.asarray(helper.geometric_centers)
        analysis_config=base._replace(return_snapshots=False,activate_snapshot_callback=False)
        def payload(physical):
            return (flow_summary(physical,base,params,registry),
                *diagnostic_payload(physical,analysis_config,registry,helper,sampling_quality=True,periodic=periodic),
                physical[registry.density_index,:,:,args.num_cells//2],
                physical[registry.pressure_index,:,:,args.num_cells//2])
        analyze=jax.jit(payload)
        def writer(side,capture=False):
            result=PilotWriter(args.output_dir/side,centers,base.grid_spacing,capture_states=capture,
                               periodic_box=tuple(base.box_size) if periodic else None)
            writers.append(result);return result
        def record(output,time,physical):
            if output.state_directory is None:
                output.receive(time,*analyze(physical))
            else:
                output.receive_snapshot(time,physical,*analyze(physical))
        online=writer('online',args.audit_verification)
        evolved=evolve_events(engine,times,consume=lambda t,s:record(online,t,s))
        online.close()
        np.testing.assert_allclose([r['time'] for r in online.flow],times,rtol=0,atol=1e-6)
        mass_error=max(abs(r['mass']/online.flow[0]['mass']-1) for r in online.flow)
        if mass_error>1e-5 or online.flow[-1]['kinetic_energy']<=0:
            raise AssertionError('Periodic flow health or driven-motion check failed.')
        checks=dict(passed=True,scope='Flow health only; agreement is in equivalence.json.',
            mass_relative_error=mass_error,finite_positive_flow=True,driven_motion_present=True,events=len(times))
        equivalence=None
        if args.verify_offline:
            retained=evolve_events(engine,times,retain_states=True)
            reference=writer('offline_reference',args.audit_verification)
            for time,physical in zip(retained.time_points,retained.states):
                record(reference,time,physical)
            reference.close()
            driver=compare_driving_histories(evolved,retained)
            if args.audit_verification:
                replay=writer('same_state_reference');repeat=writer('same_state_repeat')
                for row,physical in zip(online.flow,online.states):
                    replay.receive_replay(row['time'],physical,*analyze(physical))
                    repeat.receive_replay(row['time'],physical,*analyze(physical))
                replay.close();repeat.close()
                retained_repeat=evolve_events(engine,times,retain_states=True)
                equivalence=full_verification(args.output_dir,online,reference,replay,repeat,
                    retained,retained_repeat,np.asarray(evolved.final_state),
                    ['density','velocity_x','velocity_y','velocity_z','pressure'])
                driver_repeat=compare_driving_histories(retained,retained_repeat)
                equivalence['repeated_driving_carry_exact']=driver_repeat['exact']
                equivalence['passed'] &= driver_repeat['exact']
            else:
                equivalence=compact_verification(args.output_dir,evolved.final_state,retained.final_state)
                driver_repeat=None
            counts_equal=evolved.segment_iterations==retained.segment_iterations
            equivalence.update(shared_hydro_executable=True,
                driving_carry_matches=driver['passed'],driving_carry_exact=driver['exact'],
                segment_iteration_counts_match=counts_equal,
                online_segment_iterations=evolved.segment_iterations,
                reference_segment_iterations=retained.segment_iterations)
            equivalence['passed'] &= driver['passed'] and counts_equal
            report_path=args.output_dir/'verification_detailed.json'
            report=json.loads(report_path.read_text())
            report.update(summary=equivalence,driving_carry=driver,repeated_driving_carry=driver_repeat,
                execution_scope='Same compiled advance executable in both modes; validates execution/data handling, not independent physics.')
            report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            (args.output_dir/'equivalence.json').write_text(json.dumps(equivalence,indent=2)+'\n')
        for name,h in hashes.items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:
                raise AssertionError('Source changed during execution: '+name)
        metadata.update(actual_times=[r['time'] for r in online.flow],final_flow=online.flow[-1],
            hydro_executables_compiled=1,hydro_advance_calls=engine.call_count,
            online_segment_iterations=evolved.segment_iterations,source_files_unchanged=True)
        (args.output_dir/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
        if equivalence is not None and not equivalence['passed']:
            raise AssertionError('Strict equivalence failed; all checks were saved in verification_detailed.json.')
        metadata['status']='complete'
    except Exception as error:
        metadata.update(status='failed',error=str(error));raise
    finally:
        for output in writers:output.close()
        meta_path.write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(equivalence or checks,indent=2),flush=True)
    return equivalence or checks


def argument_parser():
    parser=base_argument_parser()
    parser.add_argument('--periodic-analysis',action='store_true',
                        help='Opt-in periodic halo analysis and wrapped source-free catalogs; no periodic group tracking.')
    return parser


if __name__=='__main__':
    run(argument_parser().parse_args())
