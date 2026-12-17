"""Fixed staggered four-wind application using frozen periodic analysis rules."""

import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from astronomix import get_helper_data
from astronomix._modules._stellar_wind.stellar_wind_options import WindConfig
from astronomix._modules._turbulence_driving import turnover_time, update_interval
from experiments.turbulence.run_hydro_pilot import flow_summary
from experiments.turbulence.run_tracked_pilot import argument_parser as base_parser
from experiments.turbulence.run_wind_energy_pilot import source_files as pilot_sources
from experiments.turbulence.four_wind_setup import (
    build_problem,
    source_history,
    centered_mass,
    check_baseline,
    BASELINE,
    HOST_REDUCTIONS,
)
from experiments.turbulence.separate_evolution import (
    evolve_events,
    compare_driving_histories,
)
from experiments.turbulence.verification import compact_verification
from experiments.turbulence.tracking_products import verify_saved_replay
from experiments.turbulence.four_wind_integration import (
    FourWindHydroAdvance,
    FourWindPilotWriter,
    FourWindEnergyProducts,
)
from experiments.turbulence.wind_energy_products import verify_energy_products
from experiments.wind_bubble.run_online_bubble import diagnostic_payload


def source_files():
    return list(
        dict.fromkeys(
            [
                *pilot_sources(),
                Path(__file__),
                BASELINE,
                HOST_REDUCTIONS,
                Path("experiments/turbulence/four_wind_setup.py"),
                Path("experiments/turbulence/four_wind_integration.py"),
                Path("experiments/wind_bubble/four_bubble_setup.py"),
            ]
        )
    )


def run(args):
    state, base, params, registry, centers, budget = build_problem(args)
    if args.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("A GPU was required but JAX selected another backend.")

    times = np.asarray(params.snapshot_timepoints)
    starts = base.wind_config.source_start_times
    positions = base.wind_config.source_positions
    strengths = base.wind_config.source_strengths

    plan = dict(
        num_cells=args.num_cells,
        t_end=args.t_end,
        requested_times=times.tolist(),
        initial_pressure=args.pressure,
        cfl=args.cfl,
        configured_dt_max=args.dt_max,
        seed=args.seed,
        driving_velocity=args.driving_velocity,
        turnover_time=float(
            turnover_time(
                base.turbulence_driving_config, params.turbulence_driving_params
            )
        ),
        pattern_update_interval=float(
            update_interval(
                base.turbulence_driving_config, params.turbulence_driving_params
            )
        ),
        gamma=float(params.gamma),
        equation_of_state="adiabatic_ideal_gas",
        mhd=False,
        winds=True,
        boundary="periodic",
        periodic_analysis=True,
        analysis_halo_cells=16,
        upstream_commit="09ca814980ec1f170f94febbfcd577b06ae762d3",
        execution="separate_compiled_hydro_and_analysis",
        same_hydro_executable_reused=True,
        driving_carry_preserved=True,
        restart_at_wind_activation=False,
        source_positions=[list(p) for p in positions],
        source_start_times=list(starts),
        source_strengths=list(strengths),
        requested_source_start_times=args.source_start_times,
        frozen_baseline_commit=check_baseline(),
        frozen_baseline_manifest=str(BASELINE),
        host_reduction_version_manifest=str(HOST_REDUCTIONS),
        injection_radius=args.wind_radius,
        wind_mass_parameter=args.wind_mass_rate,
        wind_terminal_velocity=args.wind_velocity,
        injection_scheme="existing finite-volume EI",
        catalog_schema=6,
        source_selection="outside every active injection sphere only",
        group_tracking_enabled=True,
        tracking_support_backend=args.support_backend,
        tracking_physical_identity_established=False,
        source_ownership_established=False,
        tracking_energy_integration=True,
        surface_integrated_power_enabled=True,
        energy_execution=(
            "current host catalog and same emitted tracking delta; no saved-catalog "
            "readback in live path"
        ),
        energy_scope=(
            "Accumulated measured dissipated energy on accepted geometric segments; "
            "not wind-only heating or gas-energy budget."
        ),
        mass_reduction=(
            "Unit-density-centered float32 sum; independently checked against "
            "retained-state host float64 sums."
        ),
        stationary_turbulence_established=False,
        source_planes=["xy z=.375", "xy z=.625", "xz y=.375", "xz y=.625"],
        match_source_budget=str(args.match_source_budget)
        if args.match_source_budget
        else None,
        **budget,
    )
    if args.preflight_only:
        print(json.dumps(plan, indent=2))
        return plan
    args.output_dir.mkdir(parents=True, exist_ok=False)

    hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files()
    }
    if args.match_source_budget:
        hashes[str(args.match_source_budget)] = hashlib.sha256(
            args.match_source_budget.read_bytes()
        ).hexdigest()

    metadata = dict(
        plan,
        status="running",
        backend=jax.default_backend(),
        jax=jax.__version__,
        python=platform.python_version(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256=hashes,
    )
    meta_path = args.output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")

    writers = []
    succeeded = False
    try:
        engine = FourWindHydroAdvance(state, base, params, registry)
        analysis_config = base._replace(
            wind_config=WindConfig(),
            return_snapshots=False,
            activate_snapshot_callback=False,
        )
        helper = get_helper_data(analysis_config)

        plane_indices = (int(0.375 * args.num_cells), int(0.625 * args.num_cells))

        def payload(physical):
            flow = physical[
                jnp.asarray(
                    [
                        registry.density_index,
                        registry.pressure_index,
                        registry.velocity_index.x,
                        registry.velocity_index.y,
                        registry.velocity_index.z,
                    ]
                )
            ]
            planes = jnp.stack(
                [flow[:, :, :, i] for i in plane_indices]
                + [flow[:, :, i, :] for i in plane_indices]
            )
            metrics = (
                flow_summary(physical, base, params, registry)
                .at[0]
                .set(centered_mass(physical[registry.density_index], base.grid_spacing))
            )
            return (
                metrics,
                *diagnostic_payload(
                    physical,
                    analysis_config,
                    registry,
                    helper,
                    sampling_quality=True,
                    periodic=True,
                ),
                physical[registry.density_index, :, :, args.num_cells // 2],
                physical[registry.pressure_index, :, :, args.num_cells // 2],
                planes,
            )

        analyze = jax.jit(payload)

        def writer(side, *, live=False):
            w = FourWindPilotWriter(
                args.output_dir / side,
                centers,
                float(base.grid_spacing),
                tuple(base.box_size),
                positions,
                args.wind_radius,
                starts,
                strengths,
                track=live,
                support_backend=args.support_backend,
            )
            writers.append(w)
            return w

        def record(w, t, s):
            w.receive(t, *analyze(s))

        online = writer("online", live=True)
        evolved = evolve_events(
            engine, times, consume=lambda t, s: record(online, t, s)
        )
        online.close()
        actual = np.asarray([r["time"] for r in online.flow])
        np.testing.assert_allclose(actual, times, rtol=0, atol=1e-6)

        # Check the measured mass against the discrete injection budget.
        initial_mass = online.flow[0]["mass"]
        source_rows = source_history(
            actual,
            starts,
            budget["discrete_mass_rates"],
            budget["prescribed_discrete_mechanical_powers"],
            initial_mass,
        )
        mass_error = max(
            abs(row["mass"] - source["expected_mass"]) / initial_mass
            for row, source in zip(online.flow, source_rows)
        )
        with (args.output_dir / "source_history.csv").open("x", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(source_rows[0]))
            w.writeheader()
            w.writerows(source_rows)
        health_ok = mass_error <= 1e-5 and online.flow[-1]["kinetic_energy"] > 0
        checks = dict(
            passed=bool(health_ok),
            finite_positive_flow=True,
            driven_motion_present=online.flow[-1]["kinetic_energy"] > 0,
            events=len(times),
            mass_expected_injection_max_relative_error=mass_error,
            expected_final_mass=source_rows[-1]["expected_mass"],
            final_mass=online.flow[-1]["mass"],
            scope=(
                "Flow health and prescribed discrete mass budget; not shock or "
                "gas-energy-budget validation."
            ),
        )
        (args.output_dir / "checks.json").write_text(
            json.dumps(checks, indent=2) + "\n"
        )
        if not health_ok:
            raise AssertionError(
                "Mass including prescribed injection or driven-motion check "
                "failed; checks.json retained."
            )

        # Replay retained states to compare offline diagnostics with the live run.
        equivalence = None
        if args.verify_offline:
            retained = evolve_events(engine, times, retain_states=True)
            reference = writer("offline_reference")
            for t, s in zip(retained.time_points, retained.states):
                record(reference, t, s)
            reference.close()

            host_masses = [
                np.asarray(s[registry.density_index]).sum(dtype=np.float64)
                * float(base.grid_spacing) ** 3
                for s in retained.states
            ]
            np.testing.assert_allclose(
                [r["mass"] for r in reference.flow], host_masses, rtol=1e-6, atol=1e-8
            )

            equivalence = compact_verification(
                args.output_dir, evolved.final_state, retained.final_state
            )
            equivalence["mass_host_float64_reference_matches"] = True
            equivalence["mass_host_float64_max_absolute_difference"] = float(
                np.max(
                    np.abs(
                        np.asarray([r["mass"] for r in reference.flow]) - host_masses
                    )
                )
            )

            planes_check = compare_source_planes(args.output_dir, times)
            equivalence.update(planes_check)
            driving = compare_driving_histories(evolved, retained)
            counts_equal = evolved.segment_iterations == retained.segment_iterations
            equivalence.update(
                shared_hydro_executable=True,
                driving_carry_matches=driving["passed"],
                driving_carry_exact=driving["exact"],
                segment_iteration_counts_match=counts_equal,
                online_segment_iterations=evolved.segment_iterations,
                reference_segment_iterations=retained.segment_iterations,
                restart_at_wind_activation=False,
            )
            tracking = verify_saved_replay(
                args.output_dir, _products_type=FourWindEnergyProducts
            )
            equivalence.update(
                {
                    k: v
                    for k, v in tracking.items()
                    if k not in ("passed", "input_sha256", "source_sha256", "scope")
                }
            )
            energy = verify_energy_products(args.output_dir)
            equivalence.update(
                {
                    k: v
                    for k, v in energy.items()
                    if k
                    not in (
                        "passed",
                        "input_sha256",
                        "source_sha256",
                        "scope",
                        "batch_check",
                    )
                }
            )
            equivalence["passed"] &= (
                driving["passed"]
                and counts_equal
                and tracking["passed"]
                and energy["passed"]
            )
            detail = json.loads(
                (args.output_dir / "verification_detailed.json").read_text()
            )
            detail.update(
                summary=equivalence,
                driving_carry=driving,
                energy_batch_check=energy["batch_check"],
            )
            (args.output_dir / "verification_detailed.json").write_text(
                json.dumps(detail, indent=2) + "\n"
            )
            (args.output_dir / "equivalence.json").write_text(
                json.dumps(equivalence, indent=2) + "\n"
            )
            if not equivalence["passed"]:
                raise AssertionError(
                    "Strict primary/driving/tracking/energy verification "
                    "failed; reports retained."
                )

        for path, sha in hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
                raise AssertionError("Source changed during execution: " + path)
        (args.output_dir / "checks.json").write_text(
            json.dumps(checks, indent=2) + "\n"
        )

        metadata.update(
            actual_times=actual.tolist(),
            final_flow=online.flow[-1],
            source_files_unchanged=True,
            hydro_executables_compiled=1,
            hydro_advance_calls=engine.call_count,
            online_segment_iterations=evolved.segment_iterations,
            status="complete",
        )
        succeeded = True
        print(json.dumps(equivalence or checks, indent=2), flush=True)
        return equivalence or checks
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        for w in writers:
            w.primary.close(success=succeeded)
            w.close()
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n")


def compare_source_planes(root, times):
    root = Path(root)
    files = [
        [root / side / f"source_planes_{i:04d}.npz" for i in range(len(times))]
        for side in ("online", "offline_reference")
    ]
    for side, expected in zip(("online", "offline_reference"), files):
        if sorted((root / side).glob("source_planes_*.npz")) != expected:
            raise ValueError("Source plane file count differs from the event schedule.")

    exact = True
    for i, (left, right) in enumerate(zip(*files)):
        with (
            np.load(left, allow_pickle=False) as a,
            np.load(right, allow_pickle=False) as b,
        ):
            if set(a.files) != set(b.files):
                raise ValueError("Source plane fields differ.")
            if float(a["time"]) != float(times[i]) or float(b["time"]) != float(
                times[i]
            ):
                raise ValueError("Source plane time differs from the actual schedule.")
            for key in a.files:
                if key == "fields":
                    np.testing.assert_allclose(
                        a[key], b[key], rtol=1e-6, atol=1e-8, equal_nan=False
                    )
                    exact &= np.array_equal(a[key], b[key])
                else:
                    np.testing.assert_array_equal(a[key], b[key])
    return dict(
        source_planes_match=True,
        source_planes_exact=bool(exact),
        compared_source_plane_events=len(times),
    )


def argument_parser():
    parser = base_parser()
    parser.description = __doc__
    parser.add_argument(
        "--source-start-times", type=float, nargs=4, default=[0.25, 0.27, 0.29, 0.31]
    )
    parser.add_argument(
        "--source-strengths", type=float, nargs=4, default=[1.5, 1.0, 0.75, 0.75]
    )
    parser.add_argument("--wind-radius", type=float, default=0.0625)
    parser.add_argument("--wind-mass-rate", type=float, default=0.1)
    parser.add_argument("--wind-velocity", type=float, default=10.0)
    parser.add_argument("--match-source-budget", type=Path)
    parser.set_defaults(
        num_cells=32,
        num_analysis=73,
        t_end=0.45,
        pressure=0.50,
        periodic_analysis=True,
        track_shocks=True,
        support_backend="batched",
        output_dir=Path("outputs/four_winds_turbulence_n032"),
    )
    return parser


if __name__ == "__main__":
    run(argument_parser().parse_args())
