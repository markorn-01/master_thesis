"""Opt-in in-simulation power and energy for the hydrodynamic wind pilot.

Without --measure-group-energy delegate to the accepted original runner.
With it, reuse the same hydro/analysis executables and add only host products.
"""
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import jax
import numpy as np

from astronomix import get_helper_data
from astronomix._modules._stellar_wind.stellar_wind_options import WindConfig
from astronomix._modules._turbulence_driving import turnover_time, update_interval
from experiments.turbulence.run_hydro_pilot import flow_summary
from experiments.turbulence.run_wind_pilot import (
    argument_parser as base_parser, build_problem, source_history, source_files as pilot_sources, run as original_run)
from experiments.turbulence.separate_evolution import evolve_events, compare_driving_histories
from experiments.turbulence.verification import compact_verification
from experiments.turbulence.tracking_products import verify_saved_replay
from experiments.turbulence.wind_integration import WindHydroAdvance, WindPilotWriter
from experiments.turbulence.wind_energy_products import (
    WindEnergyPilotWriter, WindEnergyTrackingProducts, source_files as energy_sources, verify_energy_products)
from experiments.wind_bubble.run_online_bubble import diagnostic_payload


def source_files():
    return list(dict.fromkeys([*pilot_sources(), *energy_sources(), Path(__file__)]))


def run(args):
    if not args.measure_group_energy:
        return original_run(args)
    if not args.track_shocks:
        raise ValueError('--measure-group-energy requires --track-shocks.')
    state, base, params, registry, centers, budget = build_problem(args)
    if args.require_gpu and jax.default_backend() != 'gpu':
        raise RuntimeError('A GPU was required but JAX selected another backend.')
    times = np.asarray(params.snapshot_timepoints)
    start = base.wind_config.source_start_times[0]; position = base.wind_config.source_positions[0]
    plan = dict(num_cells=args.num_cells, t_end=args.t_end, requested_times=times.tolist(),
        initial_pressure=args.pressure, cfl=args.cfl, configured_dt_max=args.dt_max,
        seed=args.seed, driving_velocity=args.driving_velocity,
        turnover_time=float(turnover_time(base.turbulence_driving_config, params.turbulence_driving_params)),
        pattern_update_interval=float(update_interval(base.turbulence_driving_config, params.turbulence_driving_params)),
        gamma=float(params.gamma), equation_of_state='adiabatic_ideal_gas', mhd=False, winds=True,
        boundary='periodic', periodic_analysis=True, analysis_halo_cells=16,
        upstream_commit='09ca814980ec1f170f94febbfcd577b06ae762d3',
        execution='separate_compiled_hydro_and_analysis', same_hydro_executable_reused=True,
        driving_carry_preserved=True, restart_at_wind_activation=False,
        wind_position=list(position), wind_start=start, wind_start_requested=args.wind_start,
        injection_radius=args.wind_radius, wind_mass_parameter=args.wind_mass_rate,
        wind_terminal_velocity=args.wind_velocity, injection_scheme='existing finite-volume EI',
        catalog_schema=5, source_selection='outside active injection sphere only',
        group_tracking_enabled=True, tracking_support_backend=args.support_backend,
        tracking_physical_identity_established=False, source_ownership_established=False,
        tracking_energy_integration=True, surface_integrated_power_enabled=True,
        energy_execution='current host catalog and same emitted tracking delta; no saved-catalog readback in live path',
        energy_scope='Accumulated measured dissipated energy on accepted geometric segments; not wind-only heating or gas-energy budget.',
        stationary_turbulence_established=False, **budget)
    if args.preflight_only:
        print(json.dumps(plan, indent=2)); return plan
    args.output_dir.mkdir(parents=True, exist_ok=False)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files()}
    metadata = dict(plan, status='running', backend=jax.default_backend(), jax=jax.__version__,
        python=platform.python_version(), commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256=hashes)
    meta_path = args.output_dir/'metadata.json'; meta_path.write_text(json.dumps(metadata, indent=2)+'\n')
    writers = []; succeeded = False
    try:
        engine = WindHydroAdvance(state, base, params, registry)
        analysis_config = base._replace(wind_config=WindConfig(), return_snapshots=False, activate_snapshot_callback=False)
        helper = get_helper_data(analysis_config)

        def payload(physical):
            return (flow_summary(physical, base, params, registry),
                    *diagnostic_payload(physical, analysis_config, registry, helper, sampling_quality=True, periodic=True),
                    physical[registry.density_index, :, :, args.num_cells//2],
                    physical[registry.pressure_index, :, :, args.num_cells//2])

        analyze = jax.jit(payload)

        def writer(side, *, live=False):
            factory = WindEnergyPilotWriter if live else WindPilotWriter
            w = factory(args.output_dir/side, centers, float(base.grid_spacing), tuple(base.box_size), position,
                        args.wind_radius, start, track=live, support_backend=args.support_backend)
            writers.append(w); return w

        def record(w, t, s):
            w.receive(t, *analyze(s))

        online = writer('online', live=True)
        evolved = evolve_events(engine, times, consume=lambda t, s: record(online, t, s))
        online.close()
        actual = np.asarray([r['time'] for r in online.flow])
        np.testing.assert_allclose(actual, times, rtol=0, atol=1e-6)
        initial_mass = online.flow[0]['mass']
        source_rows = source_history(actual, start, budget['discrete_mass_rate'],
                                     budget['prescribed_discrete_mechanical_power'], initial_mass)
        mass_error = max(abs(row['mass']-source['expected_mass'])/initial_mass for row, source in zip(online.flow, source_rows))
        if mass_error > 1e-5 or online.flow[-1]['kinetic_energy'] <= 0:
            raise AssertionError('Mass including prescribed injection or driven-motion check failed.')
        with (args.output_dir/'source_history.csv').open('x', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=list(source_rows[0])); w.writeheader(); w.writerows(source_rows)
        checks = dict(passed=True, finite_positive_flow=True, driven_motion_present=True, events=len(times),
            mass_expected_injection_max_relative_error=mass_error, expected_final_mass=source_rows[-1]['expected_mass'],
            final_mass=online.flow[-1]['mass'], scope='Flow health and prescribed discrete mass budget; not shock or gas-energy-budget validation.')
        equivalence = None
        if args.verify_offline:
            retained = evolve_events(engine, times, retain_states=True)
            reference = writer('offline_reference')
            for t, s in zip(retained.time_points, retained.states):
                record(reference, t, s)
            reference.close()
            equivalence = compact_verification(args.output_dir, evolved.final_state, retained.final_state)
            driving = compare_driving_histories(evolved, retained)
            counts_equal = evolved.segment_iterations == retained.segment_iterations
            equivalence.update(shared_hydro_executable=True, driving_carry_matches=driving['passed'],
                driving_carry_exact=driving['exact'], segment_iteration_counts_match=counts_equal,
                online_segment_iterations=evolved.segment_iterations, reference_segment_iterations=retained.segment_iterations,
                restart_at_wind_activation=False)
            tracking = verify_saved_replay(args.output_dir, _products_type=WindEnergyTrackingProducts)
            equivalence.update({k: v for k, v in tracking.items() if k not in ('passed', 'input_sha256', 'source_sha256', 'scope')})
            energy = verify_energy_products(args.output_dir)
            equivalence.update({k: v for k, v in energy.items() if k not in
                               ('passed', 'input_sha256', 'source_sha256', 'scope', 'batch_check')})
            equivalence['passed'] &= driving['passed'] and counts_equal and tracking['passed'] and energy['passed']
            detail = json.loads((args.output_dir/'verification_detailed.json').read_text())
            detail.update(summary=equivalence, driving_carry=driving, energy_batch_check=energy['batch_check'])
            (args.output_dir/'verification_detailed.json').write_text(json.dumps(detail, indent=2)+'\n')
            (args.output_dir/'equivalence.json').write_text(json.dumps(equivalence, indent=2)+'\n')
            if not equivalence['passed']:
                raise AssertionError('Strict primary/driving/tracking/energy verification failed; reports retained.')
        for path, sha in hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
                raise AssertionError('Source changed during execution: '+path)
        (args.output_dir/'checks.json').write_text(json.dumps(checks, indent=2)+'\n')
        metadata.update(actual_times=actual.tolist(), final_flow=online.flow[-1], source_files_unchanged=True,
            hydro_executables_compiled=1, hydro_advance_calls=engine.call_count,
            online_segment_iterations=evolved.segment_iterations, status='complete')
        succeeded = True
        print(json.dumps(equivalence or checks, indent=2), flush=True)
        return equivalence or checks
    except Exception as error:
        metadata.update(status='failed', error=str(error)); raise
    finally:
        for w in writers:
            w.primary.close(success=succeeded); w.close()
        meta_path.write_text(json.dumps(metadata, indent=2)+'\n')


def argument_parser():
    parser = base_parser()
    parser.description = __doc__
    parser.add_argument('--measure-group-energy', action='store_true',
                        help='Compute periodic group power and accumulated measured energy from current host catalogs.')
    parser.set_defaults(output_dir=Path('outputs/wind_turbulence_energy_pilot_n032'))
    return parser


if __name__ == '__main__':
    run(argument_parser().parse_args())
