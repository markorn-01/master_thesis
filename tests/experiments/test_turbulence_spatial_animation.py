"""Periodic slice selection and honest display geometry for saved catalogs."""

import unittest

import numpy as np

from experiments.turbulence.animate_spatial import (
    display_indices,
    periodic_slab_mask,
    validate_catalog,
)


class TurbulenceSpatialAnimationTests(unittest.TestCase):
    def catalog(self):
        return dict(
            schema_version=np.array(4),
            catalog_kind=np.array("periodic_unlabeled_surface_samples"),
            source_positions=np.empty((0, 3)),
            periodic_box_size=np.ones(3),
            grid_shape=np.array([4, 4, 4]),
            grid_spacing=np.array(0.25),
            positions=np.array([[0.125, 0.125, 0.125], [0.875, 0.875, 0.875]]),
            grid_indices=np.array([[0, 0, 0], [3, 3, 3]]),
            mach=np.array([2.0, np.nan]),
            mach_valid=np.array([True, False]),
            time=np.array(0.25),
        )

    def test_slab_wraps_across_the_periodic_cut(self):
        positions = np.array(
            [[0.5, 0.5, 0.99], [0.5, 0.5, 0.01], [0.5, 0.5, 0.5], [0.5, 0.5, np.nan]]
        )

        np.testing.assert_array_equal(
            periodic_slab_mask(positions, 0.0, 1.0, 0.02), [True, True, False, False]
        )
        np.testing.assert_array_equal(
            periodic_slab_mask(positions, 1.0, 1.0, 0.02), [True, True, False, False]
        )

    def test_slab_excludes_distant_points_instead_of_projecting_all_samples(self):
        positions = np.array([[0.1, 0.2, 0.50], [0.1, 0.2, 0.52], [0.1, 0.2, 0.7]])

        np.testing.assert_array_equal(
            periodic_slab_mask(positions, 0.5, 1.0, 0.025), [True, True, False]
        )

    def test_display_thinning_is_repeatable_and_keeps_all_small_catalogs(self):
        np.testing.assert_array_equal(display_indices(7, 20), np.arange(7))
        chosen = display_indices(100, 10)

        self.assertEqual(len(chosen), 10)
        self.assertEqual(len(np.unique(chosen)), 10)
        self.assertEqual(chosen[0], 0)
        self.assertEqual(chosen[-1], 99)
        np.testing.assert_array_equal(chosen, display_indices(100, 10))
        self.assertEqual(len(display_indices(0, 10)), 0)

    def test_valid_catalog_retains_samples_with_invalid_mach(self):
        c = self.catalog()
        box, shape, dx = validate_catalog(c, 0.25)

        np.testing.assert_array_equal(box, [1, 1, 1])
        np.testing.assert_array_equal(shape, [4, 4, 4])
        self.assertEqual(dx, 0.25)
        self.assertEqual(len(c["positions"]), 2)

    def test_unwrapped_or_duplicate_halo_geometry_is_rejected(self):
        c = self.catalog()
        c["positions"][1, 0] = 1.0
        with self.assertRaisesRegex(ValueError, "canonical"):
            validate_catalog(c, 0.25)
        c = self.catalog()
        c["grid_indices"][1] = c["grid_indices"][0]
        with self.assertRaisesRegex(ValueError, "unique physical"):
            validate_catalog(c, 0.25)

    def test_wrong_times_and_misleading_mach_flags_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "time"):
            validate_catalog(self.catalog(), 0.3)
        c = self.catalog()
        c["mach_valid"][1] = True
        with self.assertRaisesRegex(ValueError, "validity"):
            validate_catalog(c, 0.25)

    def test_invalid_slab_and_display_settings_are_rejected(self):
        for width in (0.0, -0.1, np.nan, 0.6):
            with self.subTest(width=width), self.assertRaises(ValueError):
                periodic_slab_mask(np.zeros((1, 3)), 0.0, 1.0, width)
        with self.assertRaises(ValueError):
            display_indices(2, 0)


if __name__ == "__main__":
    unittest.main()
