"""Small ideal-gas hydro pilot of the pinned upstream turbulence driver.

No magnetic fields, winds, group ancestry or accumulated-energy interpretation.
The old nonwrapping shock finder is reused for execution-equivalence checks;
complete periodic shock detection is explicitly NOT established by this pilot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from astronomix import (SimulationConfig, SimulationParams, TurbulenceDrivingConfig,
    TurbulenceDrivingParams, construct_primitive_state, finalize_config,
    get_helper_data, get_registered_variables, time_integration)
from astronomix.option_classes.simulation_config import (
    BoundarySettings, BoundarySettings1D, PERIODIC_BOUNDARY, SnapshotSettings)
from astronomix.time_stepping._utils import _unpad
from astronomix._modules._turbulence_driving import turnover_time, update_interval
from experiments.wind_bubble.run_online_bubble import diagnostic_payload
from experiments.wind_bubble.run_two_bubbles import CollisionWriter


FLOW_NAMES = ('mass', 'kinetic_energy', 'internal_energy', 'gas_energy',
    'density_min', 'density_max', 'pressure_min', 'pressure_max', 'velocity_rms',
    'rms_local_mach', 'momentum_x', 'momentum_y', 'momentum_z')


def validate_args(args):
    if args.num_cells < 8 or args.num_cells % 8:
        raise ValueError('num-cells must be a multiple of eight and at least eight.')
    if args.num_analysis < 3:
        raise ValueError('At least three analysis events are required.')
    values = [args.t_end, args.dt_max, args.driving_velocity, args.pressure,args.cfl]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError('Time, step limit, driving velocity, pressure and CFL number must be finite and positive.')
    if args.cfl>1:
        raise ValueError('The CFL number must not exceed one.')
    if args.verify_offline and args.num_cells > 64:
        raise ValueError('Stored-state verification is limited to 64 cubed.')
    if getattr(args, 'audit_verification', False) and (
            not args.verify_offline or args.num_cells > 32 or args.num_analysis > 9):
        raise ValueError('Verification audit requires --verify-offline, at most 32 cubed and nine events.')
    if getattr(args, 'trace_evolution', False) and not getattr(args, 'audit_verification', False):
        raise ValueError('Evolution tracing requires --audit-verification.')


def build_problem(args):
    validate_args(args)
    side = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    config = SimulationConfig(dimensionality=3, num_cells=args.num_cells, box_size=1.,
        mhd=False, donate_state=False, progress_bar=False, print_elapsed_time=False,
        return_snapshots=True, use_specific_snapshot_timepoints=True, num_snapshots=args.num_analysis,
        snapshot_settings=SnapshotSettings(return_states=True, return_final_state=True),
        boundary_settings=BoundarySettings(side, side, side),
        turbulence_driving_barrier=args.hydro_driving_barrier,
        turbulence_driving_config=TurbulenceDrivingConfig(turbulence_driving=True, random_seed=args.seed))
    rv = get_registered_variables(config)
    ones = jnp.ones((args.num_cells,)*3)
    state = construct_primitive_state(config=config, registered_variables=rv, density=ones,
        velocity_x=0*ones, velocity_y=0*ones, velocity_z=0*ones, gas_pressure=args.pressure*ones)
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=args.t_end, dt_max=args.dt_max, gamma=5/3,C_cfl=args.cfl,
        snapshot_timepoints=jnp.asarray(np.linspace(0, args.t_end, args.num_analysis), dtype=state.dtype),
        turbulence_driving_params=TurbulenceDrivingParams(velocity=args.driving_velocity))
    return state, config, params, rv


def flow_summary(state, config, params, rv):
    rho, pressure = state[rv.density_index], state[rv.pressure_index]
    velocity = state[jnp.asarray(tuple(rv.velocity_index))]
    speed2 = jnp.sum(velocity**2, axis=0)
    volume = config.grid_spacing**3
    kinetic = .5*jnp.sum(rho*speed2)*volume
    internal = jnp.sum(pressure)/(params.gamma-1)*volume
    momentum = jnp.sum(rho[None]*velocity, axis=(1, 2, 3))*volume
    return jnp.asarray([jnp.sum(rho)*volume, kinetic, internal, kinetic+internal,
        jnp.min(rho), jnp.max(rho), jnp.min(pressure), jnp.max(pressure),
        jnp.sqrt(jnp.mean(speed2)), jnp.sqrt(jnp.mean(speed2*rho/(params.gamma*pressure))), *momentum])


class PilotWriter:
    def __init__(self, path, centers, spacing, *, capture_states=False,periodic_box=None):
        self.primary = CollisionWriter(path, centers, spacing, sources=(),periodic_box=periodic_box)
        self.path = Path(path)
        self.flow = []
        self.states = []
        self.input_hashes = []
        self.state_directory = self.path.parent/'validation_states'/self.path.name if capture_states else None
        if self.state_directory is not None:
            self.state_directory.mkdir(parents=True, exist_ok=False)

    def receive(self, time, metrics, *fields):
        metrics = np.asarray(metrics)
        if metrics.shape != (len(FLOW_NAMES),) or not np.isfinite(metrics).all():
            raise ValueError('Invalid flow summary.')
        if metrics[4] <= 0 or metrics[6] <= 0:
            raise ValueError('Nonpositive density or pressure.')
        self.primary.receive(time, *fields)
        self.flow.append(dict(time=float(time), **dict(zip(FLOW_NAMES, map(float, metrics)))))

    def receive_snapshot(self, time, physical, metrics, *fields):
        """Verification-only host capture of the SAME input analyzed online."""
        if self.state_directory is None:
            raise ValueError('Full-state capture was not enabled.')
        physical = np.array(physical, copy=True)
        expected = (5, *self.primary.centers.shape[:-1])
        if physical.shape != expected or not np.isfinite(physical).all():
            raise ValueError('Invalid captured physical state.')
        self.receive(time, metrics, *fields)
        self.states.append(physical)
        np.savez_compressed(self.state_directory/f'state_{len(self.states)-1:04d}.npz',
                            time=np.asarray(time), state=physical)

    def receive_replay(self, time, physical, metrics, *fields):
        self.receive(time, metrics, *fields)
        self.input_hashes.append(hashlib.sha256(np.asarray(physical).tobytes(order='C')).hexdigest())

    def close(self):
        self.primary.close()
        with (self.path/'flow_history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['time', *FLOW_NAMES])
            writer.writeheader(); writer.writerows(self.flow)


def run(args):
    state, base, params, rv = build_problem(args)
    if args.require_gpu and jax.default_backend() != 'gpu':
        raise RuntimeError('A GPU was required but JAX selected another backend.')
    plan = dict(scope='Pinned upstream driving imported into thesis hydro core; not a full upstream upgrade.',
        upstream_commit='09ca814980ec1f170f94febbfcd577b06ae762d3',
        num_cells=args.num_cells, mhd=False, winds=False, equation_of_state='ideal_gas', gamma=5/3,cfl=float(params.C_cfl),
        boundary='periodic', seed=args.seed, t_end=args.t_end, dt_max=args.dt_max,
        requested_times=np.asarray(params.snapshot_timepoints).tolist(), initial_pressure=args.pressure,
        driving_velocity=args.driving_velocity, solenoidal_weight=.5, amplitude_auto_adjust=False,
        turnover_time=float(turnover_time(base.turbulence_driving_config, params.turbulence_driving_params)),
        pattern_update_interval=float(update_interval(base.turbulence_driving_config, params.turbulence_driving_params)),
        shock_boundary_scope='Existing nonwrapping finder on a periodic gas grid; not complete periodic-surface validation.',
        stationary_turbulence_established=False, group_tracking_enabled=False, dissipated_energy_integration_enabled=False,
        verification_only_full_state_capture=args.audit_verification,
        stored_solver_repetitions=(2 if args.audit_verification else 1) if args.verify_offline else 0,
        analyzer_replays_of_identical_online_states=2 if args.audit_verification else 0)
    plan.update(validation_step_trace=args.trace_evolution, solver_split=base.split,
                max_adaptive_timestep_option=base.use_max_adaptive_timestep,
                hydro_driving_barrier=base.turbulence_driving_barrier)
    if args.preflight_only:
        print(json.dumps(plan, indent=2)); return plan
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path('astronomix/time_stepping/time_integration.py'),
        Path('astronomix/_finite_volume/_timestep_estimation/_timestep_estimator.py'),
        Path('astronomix/option_classes/simulation_config.py'), Path('astronomix/option_classes/simulation_params.py'),
        Path('experiments/shock/analyze_state.py'), Path('experiments/wind_bubble/run_online_bubble.py'),
        Path('experiments/wind_bubble/run_two_bubbles.py'), Path('experiments/wind_bubble/sparse_surfaces.py'),
        Path('experiments/turbulence/verification.py'), Path('experiments/turbulence/audit_pilot_comparison.py'),
        Path('experiments/turbulence/step_trace.py'),
        *Path('astronomix/_modules/_turbulence_driving').glob('*'),
        *Path('astronomix/_physics_modules/_shock_finder').glob('*.py')]
    fingerprints = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()}
    metadata = dict(plan, status='running', backend=jax.default_backend(), jax=jax.__version__,
        python=platform.python_version(), commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256=fingerprints)
    meta_path = args.output_dir/'metadata.json'
    meta_path.write_text(json.dumps(metadata, indent=2)+'\n')
    helper = get_helper_data(base)
    config = base._replace(return_snapshots=False, activate_snapshot_callback=True)
    analysis = config._replace(activate_snapshot_callback=False)
    online = reference = replay = replay_repeat = None
    equivalence = None
    trace = None
    observer = None
    if args.trace_evolution:
        from experiments.turbulence.step_trace import StepTrace
        trace = StepTrace(args.output_dir)

        def observer(time, dt, driving, hydro, driven):
            jax.debug.callback(trace.receive, time, time+dt, dt, driving.step,
                driving.ou_phases, jax.random.key_data(driving.key), driving.amplitude_adjustment,
                _unpad(hydro, config), _unpad(driven, config), ordered=True)

    def payload(physical):
        return (flow_summary(physical, base, params, rv),
            *diagnostic_payload(physical, analysis, rv, helper, sampling_quality=True),
            physical[rv.density_index, :, :, args.num_cells//2],
            physical[rv.pressure_index, :, :, args.num_cells//2])

    def callback(time, padded, registry):
        physical = _unpad(padded, config)
        if args.audit_verification:
            jax.debug.callback(online.receive_snapshot, time, physical, *payload(physical), ordered=True)
        else:
            jax.debug.callback(online.receive, time, *payload(physical), ordered=True)

    try:
        centers = np.asarray(helper.geometric_centers)
        online = PilotWriter(args.output_dir/'online', centers, config.grid_spacing,
                             capture_states=args.audit_verification)
        if trace is not None:
            trace.begin('online')
        final = time_integration(state, config, params, rv, snapshot_callable=callback,
                                 step_observer=observer)
        jax.block_until_ready(final); jax.effects_barrier(); online.close()
        np.testing.assert_allclose([r['time'] for r in online.flow], params.snapshot_timepoints, rtol=0, atol=1e-6)
        mass_error = max(abs(r['mass']/online.flow[0]['mass']-1) for r in online.flow)
        if mass_error > 1e-5:
            raise AssertionError(f'Periodic mass drift exceeds tolerance: {mass_error}')
        if online.flow[-1]['kinetic_energy'] <= 0:
            raise AssertionError('No driven motion developed.')
        checks = dict(passed=True, scope='Flow health only; strict agreement is recorded in equivalence.json.',
                      mass_relative_error=mass_error, finite_positive_flow=True,
                      driven_motion_present=True, events=len(online.flow))
        if args.verify_offline:
            if trace is not None:
                trace.begin('offline_reference')
            stored = time_integration(state, base, params, rv, step_observer=observer)
            jax.block_until_ready(stored); jax.effects_barrier()
            reference = PilotWriter(args.output_dir/'offline_reference', centers, config.grid_spacing,
                                    capture_states=args.audit_verification)
            compiled = jax.jit(payload)
            for time, physical in zip(np.asarray(stored.time_points), stored.states):
                if args.audit_verification:
                    reference.receive_snapshot(time, physical, *compiled(physical))
                else:
                    reference.receive(time, *compiled(physical))
            reference.close()
            if args.audit_verification:
                from experiments.turbulence.verification import full_verification
                replay = PilotWriter(args.output_dir/'same_state_reference', centers, config.grid_spacing)
                replay_repeat = PilotWriter(args.output_dir/'same_state_repeat', centers, config.grid_spacing)
                for time, physical in zip([r['time'] for r in online.flow], online.states):
                    replay.receive_replay(time, physical, *compiled(jnp.asarray(physical)))
                    replay_repeat.receive_replay(time, physical, *compiled(jnp.asarray(physical)))
                replay.close(); replay_repeat.close()
                print('Checking a second stored-state solver run with the same compiled setup...', flush=True)
                if trace is not None:
                    trace.begin('stored_repeat')
                stored_repeat = time_integration(state, base, params, rv, step_observer=observer)
                jax.block_until_ready(stored_repeat); jax.effects_barrier()
                variables = ['density', 'velocity_x', 'velocity_y', 'velocity_z', 'pressure']
                equivalence = full_verification(args.output_dir, online, reference, replay, replay_repeat,
                    stored, stored_repeat, np.asarray(final), variables)
                if trace is not None:
                    from experiments.turbulence.step_trace import finish_trace
                    trace_report = finish_trace(args.output_dir, trace,
                                                (stored.num_iterations,stored_repeat.num_iterations))
                    comparison = trace_report['independent_workflows']
                    equivalence['step_trace'] = {k:v for k,v in comparison.items() if k!='steps'}
                    equivalence['observed_step_counts'] = trace_report['step_counts']
            else:
                from experiments.turbulence.verification import compact_verification
                equivalence = compact_verification(args.output_dir, final, stored.final_state)
            (args.output_dir/'equivalence.json').write_text(json.dumps(equivalence, indent=2)+'\n')
        for name, expected in fingerprints.items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise AssertionError('Analysis source changed during the run: '+name)
        (args.output_dir/'checks.json').write_text(json.dumps(checks, indent=2)+'\n')
        metadata.update(status='complete', actual_times=[r['time'] for r in online.flow],
                        final_flow=online.flow[-1], source_files_unchanged=True)
        if equivalence is not None and not equivalence['passed']:
            print(json.dumps(equivalence, indent=2), flush=True)
            raise AssertionError('Strict equivalence failed; all checks were saved in verification_detailed.json.')
    except Exception as exc:
        metadata.update(status='failed', error=str(exc)); raise
    finally:
        if trace is not None:
            trace.close()
        for writer in (online, reference, replay, replay_repeat):
            if writer is not None: writer.close()
        meta_path.write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(checks, indent=2))
    return checks


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-cells', type=int, default=32)
    parser.add_argument('--num-analysis', type=int, default=5)
    parser.add_argument('--t-end', type=float, default=.1)
    parser.add_argument('--dt-max', type=float, default=.005)
    parser.add_argument('--cfl',type=float,default=.4,help='Hydrodynamic CFL safety factor; default preserves the original pilot.')
    parser.add_argument('--driving-velocity', type=float, default=2.)
    parser.add_argument('--pressure', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--verify-offline', action='store_true')
    parser.add_argument('--audit-verification', action='store_true',
                        help='Save small validation states and separate evolution, identical-input analysis and repeatability checks.')
    parser.add_argument('--trace-evolution', action='store_true',
                        help='Validation-only per-step clocks, driving state, and gas before/after the driving kick; requires audit verification.')
    parser.add_argument('--hydro-driving-barrier', action='store_true',
                        help='Opt-in compiler boundary before the driving kick; no per-step observer or host transfer.')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--require-gpu', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/hydro_turbulence_pilot_n032'))
    return parser


if __name__ == '__main__':
    run(argument_parser().parse_args())
