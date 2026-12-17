"""Diagnostic windows and saved-graph certificates must not invent identity."""

import copy
import unittest

import numpy as np

from experiments.turbulence.review_wind_neighborhood import (
    neighborhood_counts,
    connecting_path,
    certify_path,
)


class WindNeighborhoodTests(unittest.TestCase):
    def test_radius_counts_include_unretained_samples_and_do_not_relabel(self):
        positions = np.array(
            [[0.51, 0.5, 0.5], [0.55, 0.5, 0.5], [0.65, 0.5, 0.5], [0.85, 0.5, 0.5]]
        )
        ids = np.array([-1, 35, 7, 35])
        original = positions.copy()
        before = ids.copy()
        rows = neighborhood_counts(positions, ids, [0.5] * 3, [1] * 3, [0.1, 0.2], 35)

        self.assertEqual(rows[0]["samples"], 2)
        self.assertEqual(rows[0]["reference_segment_samples"], 1)
        self.assertEqual(rows[0]["unretained_samples"], 1)
        self.assertEqual(rows[0]["reference_segment_total"], 2)
        self.assertEqual(rows[1]["other_retained_samples"], 1)
        self.assertAlmostEqual(rows[1]["reference_fraction"], 1 / 3)
        np.testing.assert_array_equal(positions, original)
        np.testing.assert_array_equal(ids, before)

    def test_minimum_image_windows_and_empty_population_are_explicit(self):
        positions = np.array([[0.99, 0.5, 0.5], [0.51, 0.5, 0.5]])
        rows = neighborhood_counts(
            positions, np.array([35, -1]), [0.01, 0.5, 0.5], [1] * 3, [0.005, 0.03], 35
        )

        self.assertEqual(rows[0]["samples"], 0)
        self.assertIsNone(rows[0]["reference_fraction"])
        self.assertEqual(rows[1]["samples"], 1)
        self.assertEqual(rows[1]["reference_fraction"], 1.0)
        for radii in ([0.2, 0.1], [0.0], [np.nan]):
            with self.assertRaises(ValueError):
                neighborhood_counts(
                    positions, np.array([35, -1]), [0.5] * 3, [1] * 3, radii, 35
                )

    def example(self):
        positions = np.column_stack(
            ([0.01, 0.09, 0.19, 0.31], np.zeros(4), np.zeros(4))
        )
        ids = np.full(4, 35)
        edges = np.array([[0, 1], [1, 2], [2, 3]])
        return positions, ids, edges

    def test_path_uses_only_existing_edges_within_the_same_retained_segment(self):
        positions, ids, edges = self.example()
        path = connecting_path(edges, ids, positions[:, 0], 0.1, 0.3)

        self.assertEqual(path["source_rows"], [0, 1, 2, 3])
        self.assertEqual(path["segment_id"], 35)
        other = ids.copy()
        other[2] = 7

        self.assertIsNone(connecting_path(edges, other, positions[:, 0], 0.1, 0.3))
        self.assertIsNone(
            connecting_path(edges, np.full(4, -1), positions[:, 0], 0.1, 0.3)
        )
        self.assertIsNone(connecting_path(edges[:1], ids, positions[:, 0], 0.1, 0.3))

    def test_certificate_checks_saved_edges_distance_and_signed_normals(self):
        positions, ids, edges = self.example()
        normals = np.tile([1.0, 0, 0], (4, 1))
        box = np.ones(3)
        settings = dict(grouping_radius_cells=1.5, normal_angle=60.0)
        path = connecting_path(edges, ids, positions[:, 0], 0.1, 0.3)
        result = certify_path(path, positions, normals, edges, box, 0.1, settings)

        self.assertEqual(result["edges"], 3)
        self.assertTrue(result["all_edges_certified"])
        self.assertAlmostEqual(result["maximum_edge_length_cells"], 1.2)
        with self.assertRaisesRegex(ValueError, "absent"):
            certify_path(path, positions, normals, edges[:1], box, 0.1, settings)
        with self.assertRaisesRegex(ValueError, "criteria"):
            certify_path(path, positions, normals, edges, box, 0.05, settings)
        opposed = normals.copy()
        opposed[2] *= -1
        with self.assertRaisesRegex(ValueError, "criteria"):
            certify_path(path, positions, opposed, edges, box, 0.1, settings)

        self.assertIsNone(
            certify_path(None, positions, normals, edges, box, 0.1, settings)
        )


if __name__ == "__main__":
    unittest.main()
