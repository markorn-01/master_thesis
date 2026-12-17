"""The GPU mismatch audit must report differences, not relax them away."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.turbulence.audit_pilot_comparison import (
    array_difference,
    compare_saved,
)


class PilotComparisonAuditTests(unittest.TestCase):
    def test_reported_pressure_scale_difference_still_fails_original_policy(self):
        reference = np.full((32, 32), 0.05, np.float32)
        actual = reference.copy()
        actual.flat[:50] += np.float32(2.0861626e-7)
        r = array_difference(actual, reference)

        self.assertFalse(r["passed"])
        self.assertEqual(r["mismatched_elements"], 50)
        self.assertGreater(r["max_strict_tolerance_ratio"], 1)

    def test_matching_nans_and_infinities_pass_but_pattern_changes_fail(self):
        a = np.array([0.0, np.nan, np.inf, -np.inf])

        self.assertTrue(array_difference(a, a)["passed"])
        b = a.copy()
        b[1] = 0

        self.assertFalse(array_difference(a, b)["passed"])

    def test_histogram_and_discrete_comparisons_are_exact(self):
        self.assertFalse(
            array_difference(np.array([1, 2]), np.array([1, 3]), exact=True)["passed"]
        )
        self.assertFalse(
            array_difference(np.array([1.0 + 1e-9]), np.array([1.0]), exact=True)[
                "passed"
            ]
        )
        self.assertFalse(array_difference(np.zeros(2), np.zeros(3))["passed"])

    def test_whole_audit_collects_later_failures_and_does_not_claim_full_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for side in ("online", "offline_reference"):
                path = root / side
                path.mkdir()
                for prefix in ("surfaces", "histograms", "slice"):
                    for event in range(2):
                        np.savez(
                            path / f"{prefix}_{event:04d}.npz",
                            pressure=np.array([0.05], np.float32),
                            indices=np.array([1], np.int32),
                        )
                for name in ("history.csv", "flow_history.csv"):
                    with (path / name).open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=["time", "value"])
                        writer.writeheader()
                        writer.writerow(dict(time=0.0, value=1.0))
            for event in range(2):
                np.savez(
                    root / "online" / f"slice_{event:04d}.npz",
                    pressure=np.array([0.051], np.float32),
                    indices=np.array([1], np.int32),
                )
            report = compare_saved(root)
            self.assertEqual(report["summary"]["failed_fields"], 2)
            self.assertTrue(report["summary"]["histogram_and_discrete_fields_match"])
            self.assertFalse(report["summary"]["final_state_comparison_available"])
            self.assertFalse(report["summary"]["saved_products_pass_strict_policy"])
            self.assertTrue((root / "online/slice_0000.npz").exists())


if __name__ == "__main__":
    unittest.main()
