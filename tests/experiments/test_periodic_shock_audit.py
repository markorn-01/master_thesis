"""Known planar jumps and translation controls for the boundary audit."""

import unittest

import jax.numpy as jnp
import numpy as np

from experiments.turbulence.audit_periodic_shocks import (
    periodic_planar_state,
    make_evaluator,
    summarize,
    compare_translation,
)


def measured(evaluate, state):
    return {k: np.asarray(v) for k, v in evaluate(state).items()}


class PeriodicShockAuditTests(unittest.TestCase):
    def test_fixture_has_one_compression_a_smooth_periodic_return_and_rh_fluxes(self):
        state, config, rv, rh = periodic_planar_state(16)
        a = np.asarray(state)

        np.testing.assert_array_equal(a[:, 0], a[:, -1])
        self.assertTrue(np.all(np.diff(a[1, 12:, 0, 0]) >= 0))
        self.assertEqual(config.grid_spacing, 1 / 16)
        self.assertAlmostEqual(
            rh["downstream_density"] * rh["downstream_velocity"],
            rh["upstream_density"] * rh["upstream_velocity"],
            places=12,
        )
        rho1, p1, u1 = (
            rh["upstream_density"],
            rh["upstream_pressure"],
            rh["upstream_velocity"],
        )
        rho2, p2, u2 = (
            rh["downstream_density"],
            rh["downstream_pressure"],
            rh["downstream_velocity"],
        )

        self.assertAlmostEqual(p1 + rho1 * u1 * u1, p2 + rho2 * u2 * u2, places=11)
        self.assertAlmostEqual(
            0.5 * u1 * u1 + 2.5 * p1 / rho1, 0.5 * u2 * u2 + 2.5 * p2 / rho2, places=12
        )
        np.testing.assert_allclose(a[[0, 4], 7, 0, 0], [rho1, p1], rtol=1e-6)
        np.testing.assert_allclose(a[[0, 4], 9, 0, 0], [rho2, p2], rtol=1e-6)

    def test_native_misses_the_seam_but_halo_recovers_known_surface_and_mach(self):
        state, config, rv, rh = periodic_planar_state(16)
        seam = jnp.roll(state, -8, axis=1)
        native = measured(make_evaluator(config, rv), seam)
        halo = measured(make_evaluator(config, rv, 12), seam)

        self.assertEqual(int(native["surface"].sum()), 0)
        metrics = summarize(halo, 0, 16, 5.0, rh["density_ratio"], shock_face=0)

        self.assertEqual(metrics["surface_samples"], 256)
        self.assertEqual(metrics["covered_columns"], 256)
        self.assertTrue(metrics["all_surface_mach_matches_rh"])
        self.assertTrue(metrics["all_surface_density_matches_rh"])
        self.assertLess(metrics["maximum_periodic_position_error_cells"], 1e-5)

    def test_transverse_translation_exposes_native_edge_loss(self):
        state, config, rv, rh = periodic_planar_state(16)
        native = measured(make_evaluator(config, rv), state)

        self.assertEqual(int(native["surface"].sum()), 14 * 14)
        self.assertFalse(
            compare_translation(native, native, (0, 1, 0))["surface_mask_exact"]
        )
        halo = measured(make_evaluator(config, rv, 12), state)

        self.assertTrue(
            compare_translation(halo, halo, (0, 1, 0))["surface_fields_pass"]
        )

    def test_two_halo_widths_preserve_primary_diagnostics_for_broadened_seam(self):
        state, config, rv, rh = periodic_planar_state(16, ramp_cells=2.0, axis=2)
        seam = jnp.roll(state, -8, axis=3)
        a = measured(make_evaluator(config, rv, 12), seam)
        b = measured(make_evaluator(config, rv, 16), seam)

        self.assertTrue(compare_translation(a, b, (0, 0, 0))["surface_fields_pass"])
        self.assertEqual(
            summarize(a, 2, 16, 5.0, rh["density_ratio"])["covered_columns"], 256
        )

    def test_invalid_fixtures_and_short_halo_are_rejected(self):
        for kwargs in (
            dict(n=8),
            dict(n=16, mach=np.nan),
            dict(n=16, ramp_cells=-1),
            dict(n=16, axis=3),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                periodic_planar_state(**kwargs)
        _, config, rv, _ = periodic_planar_state(16)
        with self.assertRaises(ValueError):
            make_evaluator(config, rv, 4)


if __name__ == "__main__":
    unittest.main()
