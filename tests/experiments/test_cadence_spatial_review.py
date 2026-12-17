"""Protect temporal meaning and periodic geometry in the spatial review."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.turbulence.animate_cadence_tracking import (
    available_branches,
    check_fingerprints,
    evidence_path,
    local_coordinates,
    periodic_focus,
    review_windows,
)


class CadenceSpatialReviewTests(unittest.TestCase):
    def test_periodic_closeup_keeps_seam_neighbors_together_without_moving_source_rows(
        self,
    ):
        points = np.array(
            [[0.98, 0.4, 0.5], [0.99, 0.41, 0.5], [0.01, 0.42, 0.5], [0.02, 0.43, 0.5]]
        )
        before = points.copy()
        box = np.ones(3)
        center, width = periodic_focus(points, box, 0.01)
        local = local_coordinates(points, center, box)

        self.assertLess(width[0], 0.04)
        self.assertTrue(np.all(np.abs(local) <= width + 1e-12))
        np.testing.assert_allclose(np.diff(local[:, 0]), [0.01, 0.02, 0.01], atol=1e-15)
        np.testing.assert_array_equal(points, before)

    def test_translating_the_same_periodic_fragment_preserves_local_geometry(self):
        p = np.array([[0.98, 0.2, 0.4], [0.01, 0.23, 0.44], [0.02, 0.22, 0.46]])
        center, width = periodic_focus(p, np.ones(3), 0.02)
        base = local_coordinates(p, center, np.ones(3))
        for shift in ([0.5, 0, 0], [0.25, 0.25, 0.25], [2.0, -3.0, 1.0]):
            moved = np.mod(p + shift, 1)
            c, w = periodic_focus(moved, np.ones(3), 0.02)
            np.testing.assert_allclose(w, width, atol=1e-15)
            np.testing.assert_allclose(
                local_coordinates(moved, c, np.ones(3)), base, atol=1e-15
            )

    def test_branch_banner_waits_for_child_and_never_promotes_gate_specific_events(
        self,
    ):
        rows = [
            dict(status="shared", kind="combination", available_event=18),
            dict(status="shared", kind="combination", available_event=19),
            dict(status="distance_specific", kind="combination", available_event=17),
            dict(status="shared", kind="continuation", available_event=17),
        ]

        self.assertEqual(available_branches(rows, 17), [])
        self.assertEqual(available_branches(rows, 18), rows[:1])
        self.assertEqual(available_branches(rows, 19), rows[:2])

    def test_focus_rejects_empty_nonfinite_and_nonpositive_geometry(self):
        for p, box, pad in (
            (np.empty((0, 3)), [1, 1, 1], 0.1),
            ([[np.nan, 0, 0]], [1, 1, 1], 0.1),
            ([[0, 0, 0]], [1, 0, 1], 0.1),
            ([[0, 0, 0]], [1, 1, 1], 0),
        ):
            with self.assertRaises(ValueError):
                periodic_focus(p, box, pad)

    def test_review_example_is_a_single_observation_alongside_the_long_track(self):
        rows = [
            dict(segment_id=1, event=1, time=0.1, surface_samples=100),
            dict(segment_id=1, event=2, time=0.2, surface_samples=120),
            dict(segment_id=1, event=3, time=0.3, surface_samples=110),
            dict(segment_id=2, event=0, time=0, surface_samples=300),
            dict(segment_id=3, event=2, time=0.2, surface_samples=30),
            dict(segment_id=4, event=3, time=0.3, surface_samples=20),
        ]
        branches, longest, fragment = review_windows(rows, [])

        self.assertEqual(branches, [])
        self.assertEqual([r["event"] for r in longest], [1, 2, 3])
        self.assertEqual(fragment["segment_id"], 3)

    def test_changed_evidence_is_rejected_and_only_known_remote_prefix_is_remapped(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text("{}")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            check_fingerprints({"data.json": sha}, directory)
            path.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "Evidence changed"):
                check_fingerprints({"data.json": sha}, directory)

        self.assertEqual(
            evidence_path("/export/home/mngo/master_thesis/experiments/x.py"),
            Path("experiments/x.py"),
        )
        self.assertEqual(evidence_path("/other/place/x.py"), Path("/other/place/x.py"))


if __name__ == "__main__":
    unittest.main()
