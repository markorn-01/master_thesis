"""Postprocessing controls for translated reductions and measured totals."""

import copy
import unittest

import numpy as np

from experiments.turbulence.periodic_group_power import POLICY, group_measurements
from experiments.turbulence.review_periodic_power import (
    totals,
    translation_audit,
    compare_measurements,
)

from tests.experiments.test_group_power import node
from tests.experiments.test_periodic_group_power import periodic_plane, combine


class PeriodicPowerReviewTests(unittest.TestCase):
    def test_real_catalog_style_audit_checks_representatives_and_permuted_flux(self):
        c = combine(periodic_plane(x=0), periodic_plane(x=7))
        c["thermalization_flux"] = np.linspace(1.0, 4.0, 128)
        c["upstream_inside_any_source"][70] = True
        before = copy.deepcopy(c)
        result = translation_audit(c, np.zeros(128, int), [node(0, 0, 35)])

        self.assertTrue(result["passed"])
        self.assertEqual(len(result["translations"]), 5)
        self.assertTrue(result["row_permutation_passed"])
        self.assertTrue(
            all(r["representative_source_rows_exact"] for r in result["translations"])
        )
        for key in c:
            np.testing.assert_equal(c[key], before[key])

    def test_missing_power_is_not_zero_and_ungrouped_rows_are_separate(self):
        c = periodic_plane()
        labels = np.repeat([0, -1], 32)
        c["thermalization_flux_valid"][:32] = False
        rows = group_measurements(c, labels, [node(0, 0, 35)])
        result = totals(rows, 0, 0.25)

        self.assertEqual(result["selected_samples"], 64)
        self.assertEqual(result["groups_without_usable_power"], 1)
        self.assertIsNone(result["retained_measured_power"])
        self.assertEqual(result["ungrouped_measured_power"], 1.0)
        self.assertEqual(result["all_selected_measured_power"], 1.0)
        self.assertEqual(result["usable_estimated_area_fraction"], 0.5)
        c = periodic_plane(flux=0.0)
        zero = totals(group_measurements(c, np.zeros(64, int), [node(0, 0, 0)]), 0, 0.0)

        self.assertEqual(zero["retained_measured_power"], 0.0)
        empty = totals([], 0, 0.0)

        self.assertIsNone(empty["all_selected_measured_power"])
        self.assertIsNone(empty["estimated_area"])
        self.assertFalse(POLICY["integration_enabled"])

    def test_changed_power_or_quality_counts_cannot_pass_exact_reduction_check(self):
        c = periodic_plane()
        rows = group_measurements(c, np.zeros(64, int), [node(0, 0, 0)])
        changed = copy.deepcopy(rows)
        changed[0]["measured_power"] += 0.1
        with self.assertRaises((ValueError, AssertionError)):
            compare_measurements(changed, rows, exact=True)
        changed = copy.deepcopy(rows)
        changed[0]["source_overlap_samples"] += 1
        with self.assertRaises((ValueError, AssertionError)):
            compare_measurements(changed, rows)


if __name__ == "__main__":
    unittest.main()
