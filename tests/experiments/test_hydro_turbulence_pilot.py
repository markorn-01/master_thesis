"""Physical summary definitions and source-free catalog semantics."""

import unittest

import jax.numpy as jnp
import numpy as np

from experiments.turbulence.run_hydro_pilot import (
    FLOW_NAMES,
    argument_parser,
    build_problem,
    flow_summary,
    validate_args,
)
from experiments.wind_bubble.run_two_bubbles import make_catalog


class HydroTurbulencePilotTests(unittest.TestCase):
    def test_problem_is_periodic_ideal_hydro_without_sources(self):
        args = argument_parser().parse_args(["--num-cells", "8"])
        state, config, params, rv = build_problem(args)

        self.assertFalse(config.mhd)
        self.assertFalse(config.wind_config.stellar_wind)
        self.assertTrue(config.turbulence_driving_config.turbulence_driving)
        self.assertAlmostEqual(params.gamma, 5 / 3)
        self.assertEqual(state.shape, (5, 8, 8, 8))

    def test_summary_matches_uniform_gas_analytic_values(self):
        args = argument_parser().parse_args(["--num-cells", "8", "--pressure", "1"])
        state, config, params, rv = build_problem(args)
        for index, speed in zip(rv.velocity_index, (0.1, 0.2, 0.3)):
            state = state.at[index].set(speed)
        measured = dict(
            zip(FLOW_NAMES, np.asarray(flow_summary(state, config, params, rv)))
        )
        for name, value in dict(
            mass=1.0,
            kinetic_energy=0.07,
            internal_energy=1.5,
            gas_energy=1.57,
            velocity_rms=np.sqrt(0.14),
            rms_local_mach=np.sqrt(0.14 / (5 / 3)),
            momentum_x=0.1,
            momentum_y=0.2,
            momentum_z=0.3,
        ).items():
            self.assertAlmostEqual(float(measured[name]), value, places=5, msg=name)

    def test_no_source_catalog_excludes_no_central_sphere(self):
        n = 8
        shape = (n,) * 3
        centers = np.stack(
            np.meshgrid(*([(np.arange(n) + 0.5) / n] * 3), indexing="ij"), axis=-1
        )
        mask = np.zeros(shape, bool)
        mask[3, 3, 3] = True
        zero = np.zeros(shape)
        one = np.ones(shape)
        normals = np.zeros((3, *shape))
        normals[0] = 1.0
        fields = (
            mask,
            zero,
            normals,
            2 * one,
            one,
            2 * one,
            one,
            one.astype(bool),
            one,
            one,
        )
        catalog, total = make_catalog(0.1, fields, centers, 1 / n, sources=())

        self.assertEqual(total, 1)
        self.assertEqual(len(catalog["positions"]), 1)
        self.assertEqual(catalog["source_positions"].shape, (0, 3))
        self.assertEqual(float(catalog["injection_radius"]), 0.0)
        self.assertFalse(catalog["upstream_inside_any_source"].any())
        self.assertFalse(catalog["downstream_inside_any_source"].any())

    def test_bad_pilot_settings_rejected(self):
        for flags in (
            ["--num-cells", "7"],
            ["--num-analysis", "2"],
            ["--pressure", "0"],
            ["--t-end", "nan"],
            ["--driving-velocity", "-1"],
            ["--dt-max", "0"],
            ["--num-cells", "128", "--verify-offline"],
            ["--cfl", "0"],
            ["--cfl", "nan"],
            ["--cfl", "1.1"],
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                validate_args(argument_parser().parse_args(flags))

    def test_explicit_cfl_changes_only_the_requested_step_safety_factor(self):
        args = argument_parser().parse_args(["--num-cells", "8", "--cfl", ".2"])
        _, config, params, _ = build_problem(args)

        self.assertEqual(params.C_cfl, 0.2)
        self.assertFalse(config.positivity_config.default_positivity_protection)
        self.assertEqual(params.turbulence_driving_params.velocity, 2.0)
        self.assertEqual(argument_parser().parse_args([]).cfl, 0.4)


if __name__ == "__main__":
    unittest.main()
