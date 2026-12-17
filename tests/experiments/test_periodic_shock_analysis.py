"""Periodic detection, coordinate provenance and unchanged open-boundary API."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from astronomix import get_helper_data
from astronomix.option_classes.simulation_config import (
    BoundarySettings,
    BoundarySettings1D,
    OPEN_BOUNDARY,
)
from experiments.shock.analyze_state import (
    analyze_shock_state,
    analyze_shock_state_device,
)
from experiments.shock.periodic import prepare_periodic_state
from experiments.turbulence.audit_periodic_shocks import periodic_planar_state
from experiments.wind_bubble.run_online_bubble import diagnostic_payload
from experiments.wind_bubble.run_two_bubbles import make_catalog, CollisionWriter
from experiments.wind_bubble.sparse_surfaces import wrap_periodic_catalog


def interpolate_periodic(field, points, dx):
    """Independent NumPy trilinear interpolation of a cell-centered field."""
    q = np.asarray(points) / dx - 0.5
    lower = np.floor(q).astype(int)
    frac = q - lower
    values = np.zeros(len(q))
    shape = np.asarray(field.shape)
    for corner in np.ndindex(2, 2, 2):
        corner = np.asarray(corner)
        indices = (lower + corner) % shape
        weight = np.prod(np.where(corner, frac, 1 - frac), axis=1)
        values += weight * field[tuple(indices.T)]
    return values


class PeriodicShockAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state, cls.config, cls.rv, cls.rh = periodic_planar_state(16)
        cls.helper = get_helper_data(cls.config)
        cls.analyze = staticmethod(
            jax.jit(
                lambda s: analyze_shock_state_device(
                    s, cls.config, cls.rv, cls.helper, periodic=True
                )
            )
        )
        cls.payload = staticmethod(
            jax.jit(
                lambda s: diagnostic_payload(
                    s,
                    cls.config,
                    cls.rv,
                    cls.helper,
                    sampling_quality=True,
                    periodic=True,
                )
            )
        )

    def test_faces_and_broadened_seams_recover_rh_and_count_only_physical_cells(self):
        for axis in (0, 1, 2):
            for width in (0.0, 2.0):
                with self.subTest(axis=axis, width=width):
                    state, _, _, _ = periodic_planar_state(
                        16, ramp_cells=width, axis=axis
                    )
                    state = jnp.roll(state, -8, axis=axis + 1)
                    result, mach, flux, samples = self.analyze(state)
                    mask = np.asarray(result.shock_surface_cells)
                    self.assertEqual(mask.shape, (16, 16, 16))
                    self.assertEqual(int(result.num_shocks), 256)
                    self.assertEqual(mask.sum(), 256)
                    np.testing.assert_allclose(
                        np.asarray(mach)[mask], 5.0, rtol=1e-6, atol=1e-8
                    )
                    np.testing.assert_allclose(
                        np.asarray(samples[2])[mask] / np.asarray(samples[3])[mask],
                        25 / 7,
                        rtol=1e-6,
                    )
                    self.assertTrue(np.asarray(samples[4])[mask].all())
                    self.assertTrue((np.asarray(flux)[mask] > 0).all())

    def test_periodic_masks_and_primary_fields_translate_across_faces_and_corners(self):
        base = self.analyze(self.state)
        shift = (-8, 1, 1)
        actual = self.analyze(jnp.roll(self.state, shift, axis=(1, 2, 3)))
        for name in (
            "shock_surface_cells",
            "shock_zones",
            "shock_ids",
            "shock_zone_ids",
        ):
            np.testing.assert_array_equal(
                np.asarray(getattr(actual[0], name)),
                np.roll(np.asarray(getattr(base[0], name)), shift, axis=(0, 1, 2)),
            )
        mask = np.asarray(actual[0].shock_surface_cells)
        for a, b in (
            (actual[1], base[1]),
            (actual[2], base[2]),
            *zip(actual[3][:7], base[3][:7]),
        ):
            np.testing.assert_allclose(
                np.asarray(a)[mask],
                np.roll(np.asarray(b), shift, axis=(0, 1, 2))[mask],
                rtol=1e-6,
                atol=1e-8,
            )

    def test_wrapped_endpoints_reconstruct_sampled_pressure_and_density(self):
        state = jnp.roll(self.state, -8, axis=1)
        fields = tuple(np.asarray(x) for x in self.payload(state))
        centers = np.asarray(self.helper.geometric_centers)
        catalog, total = make_catalog(
            0.0,
            fields[:10],
            centers,
            1 / 16,
            sources=(),
            periodic_box=(1.0, 1.0, 1.0),
            sample_coordinates=fields[10:13],
        )
        self.assertEqual(total, 256)
        self.assertEqual(len(catalog["positions"]), 256)
        self.assertEqual(int(catalog["schema_version"]), 4)
        self.assertTrue(catalog["sample_positions_valid"].all())
        self.assertTrue((catalog["upstream_positions_unwrapped"][:, 0] < 0).all())
        for name in ("positions", "upstream_positions", "downstream_positions"):
            self.assertTrue(((catalog[name] >= 0) & (catalog[name] < 1)).all())
        self.assertTrue((catalog["upstream_positions"][:, 0] > 0.9).all())
        for side, key in (
            ("upstream", "rho_upstream"),
            ("downstream", "rho_downstream"),
        ):
            sampled = interpolate_periodic(
                np.asarray(state[0]), catalog[side + "_positions"], 1 / 16
            )
            np.testing.assert_allclose(sampled, catalog[key], rtol=1e-6, atol=1e-8)
        result, _, _, samples = self.analyze(state)
        mask = np.asarray(result.shock_surface_cells)
        for side, index in (("upstream", 1), ("downstream", 0)):
            pressure = interpolate_periodic(
                np.asarray(state[4]), catalog[side + "_positions"], 1 / 16
            )
            np.testing.assert_allclose(
                pressure, np.asarray(samples[index])[mask], rtol=1e-6, atol=1e-8
            )

    def test_host_analyzer_crops_alternatives_and_wraps_refined_coordinates(self):
        seam = jnp.roll(self.state, -8, axis=1)
        result = analyze_shock_state(
            seam,
            self.config,
            self.rv,
            self.helper,
            periodic=True,
            center=np.array([0.0, 0.5, 0.5]),
        )
        self.assertEqual(len(result), 24)
        for value in result.values():
            self.assertEqual(value.shape[:3], (16, 16, 16))
        mask = result["surface_mask"]
        self.assertEqual(mask.sum(), 256)
        positions = result["refined_centers"][mask]
        self.assertTrue(((positions >= 0) & (positions < 1)).all())
        np.testing.assert_allclose(positions[:, 0], 0.0, atol=1e-7)
        np.testing.assert_allclose(
            result["profile_aware_mach_numbers"][mask], 5.0, rtol=1e-6, atol=1e-8
        )

    def test_open_mixed_and_unsupported_periodic_tracking_are_rejected(self):
        open_side = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
        mixed = self.config._replace(
            boundary_settings=BoundarySettings(
                open_side,
                self.config.boundary_settings.y,
                self.config.boundary_settings.z,
            )
        )
        with self.assertRaisesRegex(ValueError, "all axes"):
            self.analyze_invalid(mixed)
        with self.assertRaises(ValueError):
            prepare_periodic_state(self.state, self.config, self.rv, halo=12)
        with TemporaryDirectory() as directory, self.assertRaises(ValueError):
            CollisionWriter(
                Path(directory) / "tracking",
                np.asarray(self.helper.geometric_centers),
                1 / 16,
                sources=(),
                periodic_box=(1.0, 1.0, 1.0),
                track_shocks=True,
            )

    def analyze_invalid(self, config):
        return analyze_shock_state_device(
            self.state, config, self.rv, self.helper, periodic=True
        )

    def test_unknown_endpoint_geometry_stays_unknown_after_wrapping(self):
        catalog = dict(
            positions=np.array([[0.0, 0.5, 0.5]]),
            upstream_positions=np.full((1, 3), np.nan),
            downstream_positions=np.full((1, 3), np.nan),
            sample_positions_valid=np.array([False]),
        )
        result = wrap_periodic_catalog(catalog, (1.0, 1.0, 1.0))
        self.assertFalse(result["sample_positions_valid"][0])
        self.assertTrue(np.isnan(result["upstream_positions"]).all())


if __name__ == "__main__":
    unittest.main()
