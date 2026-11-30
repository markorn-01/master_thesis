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
from experiments.wind_bubble.run_two_bubbles import CollisionWriter, compare_outputs


FLOW_NAMES = ('mass', 'kinetic_energy', 'internal_energy', 'gas_energy',
    'density_min', 'density_max', 'pressure_min', 'pressure_max', 'velocity_rms',
    'rms_local_mach', 'momentum_x', 'momentum_y', 'momentum_z')


def validate_args(args):
    if args.num_cells < 8 or args.num_cells % 8:
        raise ValueError('num-cells must be a multiple of eight and at least eight.')
    if args.num_analysis < 3:
        raise ValueError('At least three analysis events are required.')
    values = [args.t_end, args.dt_max, args.driving_velocity, args.pressure]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError('Time, step limit, driving velocity and pressure must be finite and positive.')
    if args.verify_offline and args.num_cells > 64:
        raise ValueError('Stored-state verification is limited to 64 cubed.')


def build_problem(args):
    validate_args(args)
    side = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    config = SimulationConfig(dimensionality=3, num_cells=args.num_cells, box_size=1.,
        mhd=False, donate_state=False, progress_bar=False, print_elapsed_time=False,
        return_snapshots=True, use_specific_snapshot_timepoints=True, num_snapshots=args.num_analysis,
        snapshot_settings=SnapshotSettings(return_states=True, return_final_state=True),
        boundary_settings=BoundarySettings(side, side, side),
        turbulence_driving_config=TurbulenceDrivingConfig(turbulence_driving=True, random_seed=args.seed))
    rv = get_registered_variables(config)
    ones = jnp.ones((args.num_cells,)*3)
    state = construct_primitive_state(config=config, registered_variables=rv, density=ones,
        velocity_x=0*ones, velocity_y=0*ones, velocity_z=0*ones, gas_pressure=args.pressure*ones)
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=args.t_end, dt_max=args.dt_max, gamma=5/3,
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
    def __init__(self, path, centers, spacing):
        self.primary = CollisionWriter(path, centers, spacing, sources=())
        self.path = Path(path)
        self.flow = []

    def receive(self, time, metrics, *fields):
        metrics = np.asarray(metrics)
        if metrics.shape != (len(FLOW_NAMES),) or not np.isfinite(metrics).all():
            raise ValueError('Invalid flow summary.')
        if metrics[4] <= 0 or metrics[6] <= 0:
            raise ValueError('Nonpositive density or pressure.')
        self.primary.receive(time, *fields)
        self.flow.append(dict(time=float(time), **dict(zip(FLOW_NAMES, map(float, metrics)))))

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
        num_cells=args.num_cells, mhd=False, winds=False, equation_of_state='ideal_gas', gamma=5/3,
        boundary='periodic', seed=args.seed, t_end=args.t_end, dt_max=args.dt_max,
        requested_times=np.asarray(params.snapshot_timepoints).tolist(), initial_pressure=args.pressure,
        driving_velocity=args.driving_velocity, solenoidal_weight=.5, amplitude_auto_adjust=False,
        turnover_time=float(turnover_time(base.turbulence_driving_config, params.turbulence_driving_params)),
        pattern_update_interval=float(update_interval(base.turbulence_driving_config, params.turbulence_driving_params)),
        shock_boundary_scope='Existing nonwrapping finder on a periodic gas grid; not complete periodic-surface validation.',
        stationary_turbulence_established=False, group_tracking_enabled=False, dissipated_energy_integration_enabled=False)
    if args.preflight_only:
        print(json.dumps(plan, indent=2)); return plan
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path('astronomix/time_stepping/time_integration.py'),
        Path('astronomix/option_classes/simulation_config.py'), Path('astronomix/option_classes/simulation_params.py'),
        Path('experiments/shock/analyze_state.py'), Path('experiments/wind_bubble/run_online_bubble.py'),
        Path('experiments/wind_bubble/run_two_bubbles.py'), Path('experiments/wind_bubble/sparse_surfaces.py'),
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
    online = reference = None

    def payload(physical):
        return (flow_summary(physical, base, params, rv),
            *diagnostic_payload(physical, analysis, rv, helper, sampling_quality=True),
            physical[rv.density_index, :, :, args.num_cells//2],
            physical[rv.pressure_index, :, :, args.num_cells//2])

    def callback(time, padded, registry):
        jax.debug.callback(online.receive, time, *payload(_unpad(padded, config)), ordered=True)

    try:
        centers = np.asarray(helper.geometric_centers)
        online = PilotWriter(args.output_dir/'online', centers, config.grid_spacing)
        final = time_integration(state, config, params, rv, snapshot_callable=callback)
        jax.block_until_ready(final); jax.effects_barrier(); online.close()
        np.testing.assert_allclose([r['time'] for r in online.flow], params.snapshot_timepoints, rtol=0, atol=1e-6)
        mass_error = max(abs(r['mass']/online.flow[0]['mass']-1) for r in online.flow)
        if mass_error > 1e-5:
            raise AssertionError(f'Periodic mass drift exceeds tolerance: {mass_error}')
        if online.flow[-1]['kinetic_energy'] <= 0:
            raise AssertionError('No driven motion developed.')
        checks = dict(passed=True, mass_relative_error=mass_error, finite_positive_flow=True,
                      driven_motion_present=True, events=len(online.flow))
        if args.verify_offline:
            stored = time_integration(state, base, params, rv)
            jax.block_until_ready(stored)
            reference = PilotWriter(args.output_dir/'offline_reference', centers, config.grid_spacing)
            compiled = jax.jit(payload)
            for time, physical in zip(np.asarray(stored.time_points), stored.states):
                reference.receive(time, *compiled(physical))
            reference.close()
            equivalence = compare_outputs(online.primary, reference.primary)
            for a, b in zip(online.flow, reference.flow):
                np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(final, stored.final_state, rtol=1e-6, atol=1e-8)
            equivalence.update(flow_histories_match=True, final_gas_state_matches=True,
                final_gas_state_exact=bool(np.array_equal(np.asarray(final), np.asarray(stored.final_state))))
            (args.output_dir/'equivalence.json').write_text(json.dumps(equivalence, indent=2)+'\n')
        for name, expected in fingerprints.items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise AssertionError('Analysis source changed during the run: '+name)
        (args.output_dir/'checks.json').write_text(json.dumps(checks, indent=2)+'\n')
        metadata.update(status='complete', actual_times=[r['time'] for r in online.flow],
                        final_flow=online.flow[-1], source_files_unchanged=True)
    except Exception as exc:
        metadata.update(status='failed', error=str(exc)); raise
    finally:
        for writer in (online, reference):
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
    parser.add_argument('--driving-velocity', type=float, default=2.)
    parser.add_argument('--pressure', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--verify-offline', action='store_true')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--require-gpu', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/hydro_turbulence_pilot_n032'))
    return parser


if __name__ == '__main__':
    run(argument_parser().parse_args())
