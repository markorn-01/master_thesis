"""Opt-in periodic tracking during separated hydro analysis events.

The accepted untracked runner and numerical kernels stay unchanged. This host
orchestration uses its same compiled advance, analyzer and catalog writer,
attaching the validated periodic consumer to the existing in-memory hook.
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
from experiments.turbulence.run_hydro_pilot import build_problem,flow_summary,PilotWriter
from experiments.turbulence.run_separated_pilot import argument_parser as base_parser,run as untracked_run
from experiments.turbulence.separate_evolution import HydroAdvance,evolve_events,compare_driving_histories
from experiments.turbulence.tracking_products import PeriodicTrackingProducts,tracking_source_files,verify_saved_replay
from experiments.turbulence.verification import compact_verification
from experiments.wind_bubble.run_online_bubble import diagnostic_payload


def validate_tracking_mode(args):
    if not args.periodic_analysis:raise ValueError('--track-shocks requires --periodic-analysis.')
    if args.num_cells<16:raise ValueError('Periodic analysis requires at least 16 cells per axis.')
    if args.audit_verification or args.trace_evolution or args.hydro_driving_barrier:
        raise ValueError('The tracked pilot uses compact verification, without full-state audit/trace/barrier modes.')


def attach_tracker(writer,*,support_backend='reference'):
    """Use the existing host-catalog hook, without enabling its legacy tracker."""
    primary=writer.primary
    if primary.periodic_box is None or primary.tracking is not None:
        raise ValueError('Require a periodic source-free writer with no existing tracker.')
    primary.tracking=PeriodicTrackingProducts(primary.directory/'tracking',support_backend=support_backend)
    return writer


def source_files():
    return [Path(__file__),Path('experiments/turbulence/run_separated_pilot.py'),
        Path('experiments/turbulence/run_hydro_pilot.py'),Path('experiments/turbulence/separate_evolution.py'),
        Path('experiments/turbulence/verification.py'),Path('experiments/turbulence/audit_pilot_comparison.py'),
        Path('experiments/turbulence/check_periodic_streaming.py'),Path('experiments/shock/periodic.py'),
        Path('experiments/shock/analyze_state.py'),Path('experiments/wind_bubble/run_online_bubble.py'),
        Path('experiments/wind_bubble/run_two_bubbles.py'),Path('experiments/wind_bubble/sparse_surfaces.py'),
        Path('astronomix/time_stepping/time_integration.py'),Path('astronomix/time_stepping/_time_loop.py'),
        Path('astronomix/_finite_volume/_timestep_estimation/_timestep_estimator.py'),
        Path('astronomix/option_classes/simulation_config.py'),Path('astronomix/option_classes/simulation_params.py'),
        *tracking_source_files(),*Path('astronomix/_modules/_turbulence_driving').glob('*.py'),
        *Path('astronomix/_physics_modules/_shock_finder').glob('*.py')]


def run(args):
    support_backend=getattr(args,'support_backend','reference')
    if not args.track_shocks:
        if support_backend!='reference':raise ValueError('--support-backend batched requires --track-shocks.')
        return untracked_run(args)
    validate_tracking_mode(args)
    state,base,params,registry=build_problem(args)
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
        equation_of_state='adiabatic_ideal_gas',gamma=5/3,mhd=False,winds=False,boundary='periodic',
        same_hydro_executable_reused=True,driving_carry_preserved=True,
        periodic_analysis=True,analysis_halo_cells=16,group_tracking_enabled=True,
        tracking_mode='periodic_adjacent_two_gate_incremental',tracking_catalog_input='current_in_memory_catalog',
        tracking_support_backend=support_backend,
        tracking_delayed_support=False,tracking_physical_identity_established=False,
        tracking_energy_integration=False,stationary_turbulence_established=False,
        validation_step_trace=False,hydro_driving_barrier=False,verification_only_full_state_capture=False,
        shock_boundary_scope='Periodic halo diagnostics with canonical catalogs and incremental periodic geometric tracking.',
        boundary_clearance_meaning='Distance to coordinate cut, not a physical wall.',
        dt_max_scope='Existing unsplit CFL branch does not enforce configured dt_max; driving/CFL/event limits remain.')
    if args.preflight_only:print(json.dumps(plan,indent=2));return plan
    args.output_dir.mkdir(parents=True,exist_ok=False)
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files()}
    metadata=dict(plan,status='running',backend=jax.default_backend(),jax=jax.__version__,python=platform.python_version(),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=hashes)
    meta_path=args.output_dir/'metadata.json';meta_path.write_text(json.dumps(metadata,indent=2)+'\n')
    writers=[]
    try:
        engine=HydroAdvance(state,base,params,registry)
        helper=get_helper_data(base);centers=np.asarray(helper.geometric_centers)
        analysis_config=base._replace(return_snapshots=False,activate_snapshot_callback=False)
        def payload(physical):
            return (flow_summary(physical,base,params,registry),
                *diagnostic_payload(physical,analysis_config,registry,helper,sampling_quality=True,periodic=True),
                physical[registry.density_index,:,:,args.num_cells//2],
                physical[registry.pressure_index,:,:,args.num_cells//2])
        analyze=jax.jit(payload)
        def writer(side,tracked=False):
            result=PilotWriter(args.output_dir/side,centers,base.grid_spacing,periodic_box=tuple(base.box_size))
            writers.append(result)
            return attach_tracker(result,support_backend=support_backend) if tracked else result
        def record(output,time,physical):output.receive(time,*analyze(physical))
        online=writer('online',tracked=True)
        evolved=evolve_events(engine,times,consume=lambda t,s:record(online,t,s))
        online.close()
        np.testing.assert_allclose([r['time'] for r in online.flow],times,rtol=0,atol=1e-6)
        mass_error=max(abs(r['mass']/online.flow[0]['mass']-1) for r in online.flow)
        if mass_error>1e-5 or online.flow[-1]['kinetic_energy']<=0:
            raise AssertionError('Periodic flow health or driven-motion check failed.')
        checks=dict(passed=True,scope='Flow health only; primary/tracking agreement is in equivalence.json.',
            mass_relative_error=mass_error,finite_positive_flow=True,driven_motion_present=True,events=len(times))
        equivalence=None
        if args.verify_offline:
            retained=evolve_events(engine,times,retain_states=True)
            reference=writer('offline_reference')
            for time,physical in zip(retained.time_points,retained.states):record(reference,time,physical)
            reference.close()
            equivalence=compact_verification(args.output_dir,evolved.final_state,retained.final_state)
            driver=compare_driving_histories(evolved,retained)
            counts_equal=evolved.segment_iterations==retained.segment_iterations
            tracking=verify_saved_replay(args.output_dir)
            equivalence.update(shared_hydro_executable=True,driving_carry_matches=driver['passed'],driving_carry_exact=driver['exact'],
                online_support_backend=tracking['online_support_backend'],replay_support_backend=tracking['replay_support_backend'],
                segment_iteration_counts_match=counts_equal,online_segment_iterations=evolved.segment_iterations,
                reference_segment_iterations=retained.segment_iterations,
                streaming_tracking_match=tracking['streaming_tracking_match'],tracking_saved_replay_match=tracking['tracking_saved_replay_match'],
                tracking_full_records_exact=tracking['tracking_full_records_exact'],
                compared_tracking_events=tracking['compared_tracking_events'],compared_group_observations=tracking['compared_group_observations'],
                tracking_segment_count=tracking['segment_count'],tracking_relationships=tracking['tracking_relationships'],
                online_tracking_catalogs_read_from_disk=False)
            equivalence['passed'] &= driver['passed'] and counts_equal and tracking['passed']
            detailed=json.loads((args.output_dir/'verification_detailed.json').read_text())
            detailed.update(summary=equivalence,driving_carry=driver,
                tracking={k:v for k,v in tracking.items() if not k.endswith('sha256')},
                execution_scope='Shared hydro executable; online host catalog tracking vs post-run saved-catalog replay. No independent physical identity validation.')
            (args.output_dir/'verification_detailed.json').write_text(json.dumps(detailed,indent=2)+'\n')
            (args.output_dir/'equivalence.json').write_text(json.dumps(equivalence,indent=2)+'\n')
        for path,sha in hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:
                raise AssertionError('Source changed during execution: '+path)
        metadata.update(actual_times=[r['time'] for r in online.flow],final_flow=online.flow[-1],
            hydro_executables_compiled=1,hydro_advance_calls=engine.call_count,online_segment_iterations=evolved.segment_iterations,
            source_files_unchanged=True,tracking_summary=online.primary.tracking.metadata)
        (args.output_dir/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
        if equivalence is not None and not equivalence['passed']:raise AssertionError('Primary/tracking equivalence failed; inspect saved reports.')
        metadata['status']='complete'
    except Exception as error:metadata.update(status='failed',error=str(error));raise
    finally:
        for output in writers:
            output.primary.close(success=metadata['status']=='complete')
            output.close()
        meta_path.write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(equivalence or checks,indent=2),flush=True)
    return equivalence or checks


def argument_parser():
    parser=base_parser()
    parser.add_argument('--track-shocks',action='store_true',help='Opt in to checked periodic host-catalog tracking during analysis events.')
    parser.add_argument('--support-backend',choices=('reference','batched'),default='reference',
        help='Periodic matching support implementation; batched is opt-in and requires --track-shocks.')
    return parser


if __name__=='__main__':run(argument_parser().parse_args())
