"""One delayed thermal wind source in driven periodic hydrodynamic turbulence.

Dimensionless integration pilot, not stationary turbulence or a calibrated
stellar model. The same hydro executable/carry spans spin-up and activation.
No per-group power, accumulated energy or wind-owned shock labels are added.
"""
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import jax
import numpy as np

from astronomix import finalize_config, get_helper_data
from astronomix._modules._stellar_wind.stellar_wind_options import WindConfig, WindParams, EI
from astronomix._modules._turbulence_driving import turnover_time, update_interval
from experiments.turbulence.run_hydro_pilot import build_problem as turbulence_problem, flow_summary
from experiments.turbulence.run_tracked_pilot import argument_parser as base_parser, source_files as base_sources
from experiments.turbulence.separate_evolution import evolve_events, compare_driving_histories
from experiments.turbulence.verification import compact_verification
from experiments.turbulence.tracking_products import verify_saved_replay
from experiments.turbulence.wind_integration import WindHydroAdvance, WindPilotWriter, WindTrackingProducts
from experiments.wind_bubble.run_online_bubble import diagnostic_payload


def build_problem(args):
    state, base, params, registry = turbulence_problem(args)
    values = np.asarray([args.wind_start, args.wind_radius, args.wind_mass_rate, args.wind_velocity])
    if (not np.isfinite(values).all() or args.wind_start <= 0 or args.wind_start >= args.t_end
            or min(args.wind_radius, args.wind_mass_rate, args.wind_velocity) <= 0
            or not args.periodic_analysis or args.audit_verification or args.trace_evolution
            or args.hydro_driving_barrier):
        raise ValueError('Require positive wind parameters, 0 < wind-start < t-end and compact periodic analysis.')
    position = tuple(map(float, np.asarray(args.wind_position, dtype=state.dtype))); dx = float(base.grid_spacing)
    start = float(np.asarray(args.wind_start, dtype=state.dtype))
    if not 0 < start < float(np.asarray(args.t_end, dtype=state.dtype)):
        raise ValueError('Wind activation must remain inside the simulation interval in solver precision.')
    cells = round(args.wind_radius/dx)
    if (not np.isfinite(position).all() or cells < 1
            or not np.isclose(cells*dx, args.wind_radius, rtol=0, atol=1e-12)
            or any(p <= args.wind_radius or p >= 1-args.wind_radius for p in position)):
        raise ValueError('Wind sphere must lie strictly inside the box and its radius must be an integer number of cells.')
    base = finalize_config(base._replace(wind_config=WindConfig(
        stellar_wind=True, num_injection_cells=cells, wind_injection_scheme=EI,
        source_positions=(position,), source_strengths=(1.,), source_start_times=(start,))), state.shape)
    params = params._replace(wind_params=WindParams(wind_mass_loss_rate=args.wind_mass_rate,
                                                   wind_final_velocity=args.wind_velocity))
    centers = np.asarray(get_helper_data(base).geometric_centers)
    count = int((np.linalg.norm(centers-np.asarray(position), axis=-1) <= args.wind_radius-dx/2).sum())
    if not count:
        raise ValueError('Wind injection mask is empty at this resolution.')
    mass_rate = args.wind_mass_rate*count*dx**3/(4*np.pi*args.wind_radius**3/3)
    budget = dict(injection_cell_count=count, discrete_mass_rate=mass_rate,
                  prescribed_discrete_mechanical_power=.5*args.wind_velocity**2*mass_rate,
                  mechanical_power_scope='Prescribed EI coefficient before state-dependent pressure conversion; not measured net gas-energy input.')
    return state, base, params, registry, centers, budget


def source_history(times, start, mass_rate, power, initial_mass):
    return [dict(time=float(t), source_active=bool(t >= start),
                 active_duration=max(0., float(t)-start),
                 expected_mass=initial_mass+mass_rate*max(0., float(t)-start),
                 prescribed_accumulated_mechanical_input=power*max(0., float(t)-start)) for t in times]


def source_files():
    return list(dict.fromkeys([*base_sources(), Path(__file__), Path('experiments/turbulence/wind_integration.py'),
        *Path('astronomix/_modules/_stellar_wind').glob('*.py')]))


def run(args):
    state, base, params, registry, centers, budget = build_problem(args)
    if args.require_gpu and jax.default_backend() != 'gpu':
        raise RuntimeError('A GPU was required but JAX selected another backend.')
    times = np.asarray(params.snapshot_timepoints)
    start = base.wind_config.source_start_times[0]
    position = base.wind_config.source_positions[0]
    plan = dict(num_cells=args.num_cells, t_end=args.t_end, requested_times=times.tolist(),
                initial_pressure=args.pressure, cfl=args.cfl, configured_dt_max=args.dt_max,
                seed=args.seed, driving_velocity=args.driving_velocity,
                turnover_time=float(turnover_time(base.turbulence_driving_config, params.turbulence_driving_params)),
                pattern_update_interval=float(update_interval(base.turbulence_driving_config, params.turbulence_driving_params)),
                gamma=float(params.gamma), equation_of_state='adiabatic_ideal_gas',
                mhd=False, winds=True, boundary='periodic', periodic_analysis=True, analysis_halo_cells=16,
                upstream_commit='09ca814980ec1f170f94febbfcd577b06ae762d3',
                execution='separate_compiled_hydro_and_analysis', same_hydro_executable_reused=True,
                driving_carry_preserved=True, restart_at_wind_activation=False,
                wind_position=list(position), wind_start=start, wind_start_requested=args.wind_start,
                injection_radius=args.wind_radius, wind_mass_parameter=args.wind_mass_rate,
                wind_terminal_velocity=args.wind_velocity, injection_scheme='existing finite-volume EI',
                catalog_schema=5, source_selection='outside active injection sphere only',
                group_tracking_enabled=args.track_shocks, tracking_support_backend=args.support_backend,
                tracking_physical_identity_established=False, source_ownership_established=False,
                tracking_energy_integration=False, stationary_turbulence_established=False, **budget)
    if args.preflight_only:
        print(json.dumps(plan, indent=2)); return plan
    args.output_dir.mkdir(parents=True, exist_ok=False)
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files()}
    meta = dict(plan, status='running', backend=jax.default_backend(), jax=jax.__version__,
                python=platform.python_version(), commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                source_sha256=hashes)
    meta_path = args.output_dir/'metadata.json'; meta_path.write_text(json.dumps(meta, indent=2)+'\n')
    writers = []; succeeded = False
    try:
        engine = WindHydroAdvance(state, base, params, registry)
        # Detection operates on the physical gas, independently of injection.
        # Source selection/overlap flags use the original physical coordinates
        # on the host. Never re-inject on an enlarged analysis halo.
        analysis_config = base._replace(wind_config=WindConfig(), return_snapshots=False,
                                        activate_snapshot_callback=False)
        helper = get_helper_data(analysis_config)

        def payload(physical):
            return (flow_summary(physical, base, params, registry),
                    *diagnostic_payload(physical, analysis_config, registry, helper,
                                        sampling_quality=True, periodic=True),
                    physical[registry.density_index, :, :, args.num_cells//2],
                    physical[registry.pressure_index, :, :, args.num_cells//2])

        analyze = jax.jit(payload)

        def writer(side, track=False):
            w = WindPilotWriter(args.output_dir/side, centers, float(base.grid_spacing), tuple(base.box_size),
                                position, args.wind_radius, start,
                                track=track, support_backend=args.support_backend)
            writers.append(w); return w

        def record(w, t, s):
            w.receive(t, *analyze(s))

        online = writer('online', args.track_shocks)
        evolved = evolve_events(engine, times, consume=lambda t,s:record(online, t, s))
        online.close()
        actual = np.asarray([r['time'] for r in online.flow])
        np.testing.assert_allclose(actual, times, rtol=0, atol=1e-6)
        initial_mass = online.flow[0]['mass']
        source_rows = source_history(actual, start, budget['discrete_mass_rate'],
                                     budget['prescribed_discrete_mechanical_power'], initial_mass)
        mass_error = max(abs(row['mass']-source['expected_mass'])/initial_mass
                         for row,source in zip(online.flow, source_rows))
        if mass_error > 1e-5 or online.flow[-1]['kinetic_energy'] <= 0:
            raise AssertionError('Mass including prescribed injection or driven-motion check failed.')
        with (args.output_dir/'source_history.csv').open('x', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=list(source_rows[0])); w.writeheader(); w.writerows(source_rows)
        checks = dict(passed=True, finite_positive_flow=True, driven_motion_present=True,
                      events=len(times), mass_expected_injection_max_relative_error=mass_error,
                      expected_final_mass=source_rows[-1]['expected_mass'],
                      final_mass=online.flow[-1]['mass'],
                      scope='Flow health and prescribed discrete mass budget; not shock or gas-energy-budget validation.')
        equivalence = None
        if args.verify_offline:
            retained = evolve_events(engine, times, retain_states=True)
            reference = writer('offline_reference')
            for t,s in zip(retained.time_points, retained.states): record(reference, t, s)
            reference.close()
            equivalence = compact_verification(args.output_dir, evolved.final_state, retained.final_state)
            driver = compare_driving_histories(evolved, retained)
            counts_equal = evolved.segment_iterations == retained.segment_iterations
            equivalence.update(shared_hydro_executable=True, driving_carry_matches=driver['passed'],
                               driving_carry_exact=driver['exact'], segment_iteration_counts_match=counts_equal,
                               online_segment_iterations=evolved.segment_iterations,
                               reference_segment_iterations=retained.segment_iterations,
                               restart_at_wind_activation=False)
            if args.track_shocks:
                tracking = verify_saved_replay(args.output_dir, _products_type=WindTrackingProducts)
                equivalence.update({k:v for k,v in tracking.items() if k not in
                                    ('passed', 'input_sha256', 'source_sha256', 'scope')})
                equivalence['passed'] &= tracking['passed']
            equivalence['passed'] &= driver['passed'] and counts_equal
            detail = json.loads((args.output_dir/'verification_detailed.json').read_text())
            detail.update(summary=equivalence, driving_carry=driver)
            (args.output_dir/'verification_detailed.json').write_text(json.dumps(detail, indent=2)+'\n')
            (args.output_dir/'equivalence.json').write_text(json.dumps(equivalence, indent=2)+'\n')
            if not equivalence['passed']:
                raise AssertionError('Strict primary/driving/tracking verification failed; reports retained.')
        for path, sha in hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
                raise AssertionError('Source changed during execution: '+path)
        (args.output_dir/'checks.json').write_text(json.dumps(checks, indent=2)+'\n')
        meta.update(actual_times=actual.tolist(), final_flow=online.flow[-1], source_files_unchanged=True,
                    hydro_executables_compiled=1, hydro_advance_calls=engine.call_count,
                    online_segment_iterations=evolved.segment_iterations, status='complete')
        succeeded = True
        print(json.dumps(equivalence or checks, indent=2), flush=True)
        return equivalence or checks
    except Exception as error:
        meta.update(status='failed', error=str(error)); raise
    finally:
        for w in writers:
            w.primary.close(success=succeeded); w.close()
        meta_path.write_text(json.dumps(meta, indent=2)+'\n')


def argument_parser():
    parser = base_parser()
    parser.set_defaults(num_cells=32, num_analysis=61, t_end=.375, pressure=.50,
                        periodic_analysis=True, track_shocks=True, support_backend='batched',
                        output_dir=Path('outputs/wind_turbulence_pilot_n032'))
    parser.add_argument('--wind-start', type=float, default=.25)
    parser.add_argument('--wind-radius', type=float, default=.0625)
    parser.add_argument('--wind-position', type=float, nargs=3, default=(.5,.5,.5))
    parser.add_argument('--wind-mass-rate', type=float, default=.1)
    parser.add_argument('--wind-velocity', type=float, default=10.)
    parser.add_argument('--no-track-shocks', dest='track_shocks', action='store_false')
    return parser


if __name__ == '__main__':
    run(argument_parser().parse_args())
