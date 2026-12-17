"""Known periodic events, atomic failures and bounded owned replay state."""

import unittest
from unittest.mock import patch
import weakref

import numpy as np

from experiments.astrolink.surface_history import HistorySettings
from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory
from experiments.turbulence.check_periodic_streaming import reproduction_difference


SETTINGS = HistorySettings(max_partners=5, min_group_samples=1)


def catalog(event, points=None, normals=None):
    if points is None:
        points = [[0.4 + event * 0.001, y, 0.5] for y in (0.2, 0.21, 0.22, 0.23)]
    p = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    n = (
        np.tile([1.0, 0, 0], (len(p), 1)).astype(np.float32)
        if normals is None
        else np.asarray(normals, dtype=np.float32)
    )
    return dict(
        schema_version=np.array(4),
        catalog_kind=np.array("periodic_unlabeled_surface_samples"),
        source_positions=np.empty((0, 3)),
        periodic_box_size=np.ones(3),
        grid_shape=np.array([32, 32, 32]),
        grid_spacing=np.array(1 / 32),
        time=np.array(event * 0.01),
        positions=p,
        normals=n,
        grid_indices=np.array(np.unravel_index(np.arange(len(p)), (32, 32, 32))).T,
        mach=np.full(len(p), 2.0, np.float32),
        mach_valid=np.ones(len(p), bool),
        upstream_inside_any_source=np.zeros(len(p), bool),
        downstream_inside_any_source=np.zeros(len(p), bool),
    )


class PeriodicStreamingHistoryTests(unittest.TestCase):
    def test_complete_reproduction_record_rejects_structural_and_large_numeric_changes(
        self,
    ):
        self.assertLess(
            reproduction_difference({"score": 1.0}, {"score": 1.0 + 1e-15}), 1e-12
        )
        for a, b in (
            ({"score": 1.0}, {"score": 2.0}),
            ({"score": 1.0}, {"other": 1.0}),
            ([1, 2], [1]),
            ("assigned", "ambiguous"),
            (True, False),
        ):
            with self.assertRaises(AssertionError):
                reproduction_difference(a, b)

    def test_known_surface_crosses_periodic_seam_without_identity_reset(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        a = catalog(0, [[0.99, y, 0.5] for y in (0.2, 0.21, 0.22, 0.23)])
        b = catalog(1, [[0.01, y, 0.5] for y in (0.2, 0.21, 0.22, 0.23)])
        first = stream.push(a)
        second = stream.push(b)

        self.assertEqual(
            second["nodes"][0]["segment_id"], first["nodes"][0]["segment_id"]
        )
        self.assertTrue(second["nodes"][0]["inherited"])
        self.assertEqual(second["tracking_events"][0]["status"], "shared")
        self.assertEqual(
            second["group_statistics"][0]["start_reason"], "shared_continuation"
        )
        self.assertTrue(
            all(
                r["result"]["parameters"]["periodic_box"] == [1.0, 1.0, 1.0]
                for r in second["adjacent_records"]
            )
        )

    def test_combination_starts_new_child_id_then_continues(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        a = catalog(
            0, [[0.4, y, 0.5] for y in (0.2, 0.21, 0.22, 0.23, 0.35, 0.36, 0.37, 0.38)]
        )
        ys = (0.2, 0.21, 0.22, 0.23, 0.26, 0.29, 0.32, 0.35, 0.36, 0.37, 0.38)
        b = catalog(1, [[0.402, y, 0.5] for y in ys])
        c = catalog(2, [[0.404, y, 0.5] for y in ys])
        first = stream.push(a)
        second = stream.push(b)
        third = stream.push(c)

        self.assertEqual(len(first["nodes"]), 2)
        self.assertEqual(second["tracking_events"][0]["kind"], "combination")
        self.assertEqual(second["tracking_events"][0]["status"], "shared")
        self.assertEqual(second["relationships"][0]["parent_segments"], [0, 1])
        self.assertEqual(second["relationships"][0]["child_segments"], [2])
        self.assertFalse(second["nodes"][0]["inherited"])
        self.assertEqual(
            second["group_statistics"][0]["start_reason"], "shared_branch_new_segment"
        )
        self.assertEqual(third["nodes"][0]["segment_id"], 2)
        self.assertTrue(third["nodes"][0]["inherited"])

    def test_larger_gate_only_match_never_propagates_an_id(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        a = stream.push(catalog(0))
        b = stream.push(catalog(1, [[0.43, y, 0.5] for y in (0.2, 0.21, 0.22, 0.23)]))

        self.assertEqual(b["tracking_events"][0]["status"], "distance_specific")
        self.assertNotEqual(a["nodes"][0]["segment_id"], b["nodes"][0]["segment_id"])
        self.assertEqual(
            b["group_statistics"][0]["start_reason"], "gate_specific_no_inheritance"
        )

    def test_equal_competing_parents_remain_ambiguous(self):
        p = np.array([[0.4, y, 0.5] for y in (0.2, 0.21, 0.22, 0.23)], np.float32)
        angle = np.deg2rad(50)
        normals = np.vstack(
            [
                np.tile([np.cos(angle), np.sin(angle), 0], (4, 1)),
                np.tile([np.cos(angle), -np.sin(angle), 0], (4, 1)),
            ]
        )
        stream = PeriodicStreamingShockHistory(SETTINGS)
        a = stream.push(catalog(0, np.vstack([p, p]), normals))
        b = stream.push(catalog(1, p))

        self.assertEqual(len(a["nodes"]), 2)
        self.assertEqual(b["tracking_events"], [])
        self.assertFalse(b["nodes"][0]["inherited"])
        self.assertEqual(b["nodes"][0]["segment_id"], 2)
        self.assertTrue(
            all(
                r["result"]["children"][0]["status"] == "ambiguous"
                for r in b["adjacent_records"]
            )
        )

    def test_empty_event_breaks_continuation_without_fabricated_measurements(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        a = stream.push(catalog(0))
        empty = stream.push(catalog(1, []))
        later = stream.push(catalog(2))

        self.assertEqual(empty["group_statistics"], [])
        self.assertEqual(empty["accounting"]["detected_samples"], 0)
        self.assertNotEqual(
            a["nodes"][0]["segment_id"], later["nodes"][0]["segment_id"]
        )
        self.assertEqual(later["support_records"], [])

    def test_invalid_input_does_not_commit_a_partial_event(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        stream.push(catalog(0))
        before = stream.footprint()
        changed_grid = dict(
            catalog(1),
            periodic_box_size=np.array([2.0, 1.0, 1.0]),
            grid_shape=np.array([64, 32, 32]),
        )
        for bad in (
            catalog(0),
            changed_grid,
            dict(catalog(1), source_positions=np.array([[0.5, 0.5, 0.5]])),
            dict(catalog(1), upstream_inside_any_source=np.ones(4, bool)),
            dict(catalog(1), normals=np.zeros((4, 3))),
            dict(catalog(1), mach_valid=np.ones(4, int)),
        ):
            with self.assertRaises(ValueError):
                stream.push(bad)
            self.assertEqual(stream.footprint(), before)

        self.assertEqual(stream.push(catalog(1))["event"], 1)

    def test_matcher_failure_does_not_advance_the_stream(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        stream.push(catalog(0))
        before = stream.footprint()
        with patch(
            "experiments.turbulence.streaming_history.expanded_tracking",
            side_effect=RuntimeError("test failure"),
        ):
            with self.assertRaises(RuntimeError):
                stream.push(catalog(1))

        self.assertEqual(stream.footprint(), before)
        result = stream.push(catalog(1))

        self.assertEqual(result["event"], 1)
        self.assertEqual(result["nodes"][0]["segment_id"], 0)

    def test_caller_and_output_mutation_cannot_change_retained_geometry_or_ids(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        source = catalog(0)
        backing = np.empty((1000, 3), np.float32)
        backing[:4] = source["positions"]
        source["positions"] = backing[:4]
        a = stream.push(source)

        self.assertIsNone(stream._previous["geometry"]["positions"].base)
        source["positions"][:] = 0.9
        source["normals"][:] = 0
        a["partition"]["labels"][:] = -1
        a["nodes"][0]["segment_id"] = 999
        b = stream.push(catalog(1))
        b["adjacent_records"][0]["result"]["parameters"]["coverage"] = 0.01
        b["partition"]["labels"][:] = -1
        c = stream.push(catalog(2))

        self.assertEqual(c["nodes"][0]["segment_id"], 0)
        self.assertTrue(
            all(
                r["result"]["parameters"]["coverage"] == 0.5
                for r in c["adjacent_records"]
            )
        )

    def test_only_one_owned_catalog_survives_and_finish_releases_it(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        stream.push(catalog(0))
        old = weakref.ref(stream._previous["geometry"]["positions"])
        sizes = []
        for i in range(1, 40):
            result = stream.push(catalog(i))
            fp = result["footprint"]
            sizes.append(fp["retained_geometry_bytes"])
            self.assertEqual(fp["retained_geometry_catalogs"], 1)
            self.assertEqual(fp["retained_adjacent_intervals"], 0)
            self.assertEqual(fp["retained_group_mapping_entries"], 1)
            self.assertEqual(fp["max_processing_geometry_catalogs"], 2)

        self.assertIsNone(old())
        self.assertEqual(len(set(sizes)), 1)
        final = stream.finish()

        self.assertEqual(final["footprint"]["retained_geometry_bytes"], 0)
        self.assertEqual(final["footprint"]["retained_group_mapping_entries"], 0)
        with self.assertRaises(ValueError):
            stream.push(catalog(40))
        with self.assertRaises(ValueError):
            stream.finish()

    def test_missing_mach_stays_missing_and_empty_stream_can_finish(self):
        stream = PeriodicStreamingShockHistory(SETTINGS)
        a = catalog(0)
        a["mach"][:] = [2.0, 4.0, np.nan, -1.0]
        a["mach_valid"][:] = [True, True, False, False]
        row = stream.push(a)["group_statistics"][0]

        self.assertEqual(row["median_mach"], 3.0)
        self.assertEqual(row["invalid_mach_samples"], 2)
        b = catalog(1)
        b["mach"][:] = np.nan
        b["mach_valid"][:] = False
        row = stream.push(b)["group_statistics"][0]

        self.assertIsNone(row["median_mach"])
        self.assertEqual(row["invalid_mach_samples"], 4)
        empty = PeriodicStreamingShockHistory(SETTINGS).finish()

        self.assertEqual(empty["events_received"], 0)
        self.assertEqual(empty["segment_count"], 0)


if __name__ == "__main__":
    unittest.main()
