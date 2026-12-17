"""Pinned C++ reference and actual hydro-loop checks for the Phase 6 adapter."""

import hashlib
import json
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import enable_x64

from astronomix import (
    SimulationConfig,
    SimulationParams,
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix.option_classes.simulation_config import (
    BoundarySettings,
    BoundarySettings1D,
    PERIODIC_BOUNDARY,
    FINITE_DIFFERENCE,
    TO_DISK,
)
from astronomix._modules._turbulent_forcing._turbulent_forcing_options import (
    TurbulentForcingConfig,
)
from astronomix._modules._turbulence_driving import (
    TurbulenceDrivingConfig,
    TurbulenceDrivingParams,
    TurbulenceDrivingState,
    init_turbulence_driving,
    advance_turbulence_driving,
    apply_turbulence_driving,
    build_driving_modes,
    cell_center_coordinates,
    driving_acceleration,
    update_interval,
)
from astronomix._modules._turbulence_driving._turbulence_driving import (
    ornstein_uhlenbeck_update,
)


def problem(n=8, **changes):
    side = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    settings = dict(
        dimensionality=3,
        box_size=1.0,
        num_cells=n,
        mhd=False,
        boundary_settings=BoundarySettings(side, side, side),
        progress_bar=False,
        print_elapsed_time=False,
        donate_state=False,
        turbulence_driving_config=TurbulenceDrivingConfig(turbulence_driving=True),
    )
    config = SimulationConfig(**(settings | changes))
    registry = get_registered_variables(config)
    ones = jnp.ones((n,) * 3)
    state = construct_primitive_state(
        config=config,
        registered_variables=registry,
        density=ones,
        velocity_x=0 * ones,
        velocity_y=0 * ones,
        velocity_z=0 * ones,
        gas_pressure=ones,
    )
    return state, finalize_config(config, state.shape), registry


class TurbulenceDrivingTests(unittest.TestCase):
    def test_component_fingerprints_match_pinned_upstream(self):
        root = Path("astronomix/_modules/_turbulence_driving")
        record = json.loads((root / "UPSTREAM.json").read_text())
        for name, expected in record["files"].items():
            self.assertEqual(
                hashlib.sha256((root / name).read_bytes()).hexdigest(), expected, name
            )

    def test_three_dimensional_fields_match_cpp_reference(self):
        # Feed the C++ generator's deviates into the imported algorithm. This
        # tests an independent numerical reference, rather than self-agreement.
        with (
            enable_x64(),
            np.load(Path(__file__).parent / "data/turbgen_reference.npz") as archive,
        ):
            for case in ("parabola3d", "band3d_compressive", "band3d_solenoidal"):
                with self.subTest(case=case):
                    data = {
                        k.split("/")[1]: archive[k]
                        for k in archive.files
                        if k.startswith(case + "/")
                    }
                    p = json.loads(str(data["parameters"]))
                    config = TurbulenceDrivingConfig(
                        turbulence_driving=True,
                        spectral_form=p["spect_form"],
                        k_min=p["k_min"],
                        k_max=p["k_max"],
                        random_seed=p["random_seed"],
                        num_steps_per_turnover=p["nsteps_per_t_turb"],
                        box_size=tuple(
                            (list(map(float, p["length"].split(","))) * 3)[:3]
                        ),
                    )
                    params = TurbulenceDrivingParams(
                        velocity=p["target_vdisp"],
                        k_driving=p["k_driv"],
                        solenoidal_weight=p["sol_weight"],
                        amplitude_factor=float(p["ampl_factor"]),
                    )
                    np.testing.assert_allclose(
                        build_driving_modes(config).wave_vectors,
                        data["modes"],
                        atol=1e-13,
                    )
                    sizes = list(map(int, p["grid"].split(",")))
                    centers = [
                        cell_center_coordinates(n, length / n, dtype=jnp.float64)
                        for n, length in zip(sizes, config.box_size)
                    ]
                    phases = jnp.asarray(data["deviates"][0])
                    used = 1
                    step = -1
                    for call, (_, _, target) in enumerate(data["times"]):
                        for _ in range(int(target) - step):
                            phases = ornstein_uhlenbeck_update(
                                phases,
                                data["deviates"][used],
                                np.exp(-1 / config.num_steps_per_turnover),
                            )
                            used += 1
                        step = int(target)
                        state = TurbulenceDrivingState(
                            phases, jnp.asarray(step), jax.random.key(0), jnp.ones(3)
                        )
                        np.testing.assert_allclose(
                            driving_acceleration(state, config, params, centers),
                            data["field"][call],
                            rtol=1e-11,
                            atol=1e-12,
                        )

    def test_one_hydro_step_matches_upstream_end_kick(self):
        state, config, rv = problem(fixed_timestep=True, num_timesteps=1)
        params = SimulationParams(t_end=0.01)
        driving = advance_turbulence_driving(
            init_turbulence_driving(config.turbulence_driving_config),
            jnp.asarray(0.01),
            config.turbulence_driving_config,
            params.turbulence_driving_params,
        )
        expected = apply_turbulence_driving(state, driving, 0.01, config, params, rv)
        final = time_integration(state, config, params, rv)

        np.testing.assert_allclose(final, expected, atol=2e-7, rtol=2e-6)
        np.testing.assert_array_equal(final[rv.density_index], state[rv.density_index])
        np.testing.assert_array_equal(
            final[rv.pressure_index], state[rv.pressure_index]
        )
        momentum = np.asarray(final[jnp.asarray(tuple(rv.velocity_index))]).sum(
            axis=(1, 2, 3)
        )

        np.testing.assert_allclose(momentum, 0, atol=2e-6)

    def test_adaptive_timestep_respects_driving_update_limit(self):
        state, config, rv = problem()
        config = config._replace(return_snapshots=True, num_snapshots=1)
        from astronomix.option_classes.simulation_config import SnapshotSettings

        config = config._replace(
            snapshot_settings=SnapshotSettings(
                return_states=True, return_final_state=True
            )
        )
        params = SimulationParams(t_end=0.06, dt_max=1.0, C_cfl=10.0)
        result = time_integration(state, config, params, rv)
        # A uniform unforced gas could take one step at this CFL. The pattern
        # interval is .05 and its half-interval limit needs at least 3 steps.

        self.assertGreaterEqual(int(result.num_iterations), 3)

    def test_invalid_adapter_configurations_rejected(self):
        for change in (
            dict(mhd=True),
            dict(solver_mode=FINITE_DIFFERENCE),
            dict(snapshot_storage_mode=TO_DISK),
            dict(
                turbulent_forcing_config=TurbulentForcingConfig(turbulent_forcing=True)
            ),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                problem(**change)

    def test_invalid_runtime_parameters_rejected(self):
        state, config, rv = problem()
        for params in (
            TurbulenceDrivingParams(velocity=0),
            TurbulenceDrivingParams(velocity=np.nan),
            TurbulenceDrivingParams(solenoidal_weight=2),
            TurbulenceDrivingParams(amplitude_factor=-1),
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                time_integration(
                    state,
                    config,
                    SimulationParams(turbulence_driving_params=params),
                    rv,
                )
        with self.assertRaisesRegex(ValueError, "restart"):
            time_integration(state, config, SimulationParams(t_start=0.1), rv)

    def test_zero_amplitude_agrees_with_uniform_unforced_control(self):
        state, config, rv = problem()
        params = SimulationParams(
            t_end=0.02,
            dt_max=0.01,
            turbulence_driving_params=TurbulenceDrivingParams(amplitude_factor=0),
        )
        final = time_integration(state, config, params, rv)

        np.testing.assert_array_equal(final, state)


if __name__ == "__main__":
    unittest.main()
