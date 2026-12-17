"""Conservative IDs, exact sample accounting and causal display controls."""

import copy
import unittest

import numpy as np

from experiments.astrolink.event_tracking import event_tracking
from experiments.turbulence.build_segment_history import (
    checked_graph,
    event_rows,
    sample_segment_ids,
)
from experiments.turbulence.animate_segment_history import (
    segment_color,
    visible_history,
)


def records(groups, intervals):
    return [
        dict(
            parent_event=i,
            child_event=i + 1,
            gate_reference_cells=gate,
            result=dict(
                parents=[dict(parent_group=g) for g in groups[i]],
                children=[dict(child_group=g) for g in groups[i + 1]],
                events=events,
            ),
        )
        for i, pair in enumerate(intervals)
        for gate, events in zip((1.5, 2.5), pair)
    ]


def connection(kind, parents, children):
    return dict(kind=kind, parents=parents, children=children)


class PeriodicSegmentHistoryTests(unittest.TestCase):
    def test_real_periodic_seam_match_inherits_only_when_both_gates_accept(self):
        a = np.array([[0.99, y, 0.5] for y in (0.2, 0.4, 0.6)])
        b = a.copy()
        b[:, 0] = 0.01
        normals = np.tile([1.0, 0, 0], (len(a), 1))
        result = [
            dict(
                parent_event=0,
                child_event=1,
                gate_reference_cells=ref,
                result=event_tracking(
                    a,
                    normals,
                    np.full(3, 7),
                    b,
                    normals,
                    np.full(3, 9),
                    gate,
                    periodic_box=[1, 1, 1],
                ),
            )
            for ref, gate in ((1.5, 0.03), (2.5, 0.05))
        ]
        graph = checked_graph([[7], [9]], [0.0, 1.0], result)

        self.assertEqual([n["segment_id"] for n in graph["nodes"]], [0, 0])
        self.assertTrue(graph["nodes"][1]["inherited"])
        b[:, 0] = 0.03  # .04 minimum-image motion, outside the smaller gate.
        for r, gate in zip(result, (0.03, 0.05)):
            r["result"] = event_tracking(
                a,
                normals,
                np.full(3, 7),
                b,
                normals,
                np.full(3, 9),
                gate,
                periodic_box=[1, 1, 1],
            )
        graph = checked_graph([[7], [9]], [0.0, 1.0], result)

        self.assertEqual([n["segment_id"] for n in graph["nodes"]], [0, 1])
        self.assertEqual(graph["events"][0]["status"], "distance_specific")

    def test_branch_starts_fresh_segments_then_shared_continuation_can_inherit(self):
        for kind, groups, branch in (
            ("combination", [[0, 1], [4], [8]], connection("combination", [0, 1], [4])),
            ("separation", [[0], [4, 5], [8]], connection("separation", [0], [4, 5])),
        ):
            continuation = [connection("continuation", [4], [8])]
            with self.subTest(kind=kind):
                graph = checked_graph(
                    groups,
                    [0.0, 0.1, 0.2],
                    records(
                        groups, [([branch], [branch]), (continuation, continuation)]
                    ),
                )
                middle = next(
                    n for n in graph["nodes"] if n["event"] == 1 and n["group"] == 4
                )
                self.assertFalse(middle["inherited"])
                self.assertEqual(graph["nodes"][-1]["segment_id"], middle["segment_id"])
                self.assertTrue(graph["nodes"][-1]["inherited"])

    def test_gap_and_reused_local_label_do_not_imply_continuation(self):
        groups = [[0], [], [0]]
        graph = checked_graph(
            groups, [0.0, 1.0, 2.0], records(groups, [([], []), ([], [])])
        )

        self.assertEqual([n["segment_id"] for n in graph["nodes"]], [0, 1])
        self.assertEqual(graph["events"], [])

    def test_future_branch_does_not_rewrite_earlier_ids(self):
        groups = [[2], [4], [8, 9]]
        continuation = [connection("continuation", [2], [4])]
        branch = [connection("separation", [4], [8, 9])]
        all_records = records(groups, [(continuation, continuation), (branch, branch)])
        before = copy.deepcopy(all_records)
        graph = checked_graph(groups, [0.0, 1.0, 2.0], all_records)

        self.assertEqual([n["segment_id"] for n in graph["nodes"]], [0, 0, 1, 2])
        self.assertEqual(all_records, before)

    def test_sample_mapping_preserves_negative_flags_and_original_arrays(self):
        labels = np.array([4, -1, 7, 4, -2])
        nodes = [dict(group=4, segment_id=7), dict(group=7, segment_id=12)]
        actual = sample_segment_ids(labels, nodes)

        np.testing.assert_array_equal(actual, [7, -1, 12, 7, -2])
        np.testing.assert_array_equal(labels, [4, -1, 7, 4, -2])
        for invalid in (
            nodes[:1],
            nodes + nodes[:1],
            [nodes[0], dict(group=7, segment_id=7)],
        ):
            with self.assertRaises(ValueError):
                sample_segment_ids(labels, invalid)

    def test_source_free_stats_exclude_gray_and_invalid_mach_without_zero_filling(self):
        catalog = dict(
            positions=np.arange(15).reshape(5, 3),
            time=np.array(0.1),
            mach=np.array([2.0, 4.0, np.nan, -1.0, 9.0]),
            mach_valid=np.array([True, True, False, True, True]),
            upstream_inside_any_source=np.zeros(5, bool),
            downstream_inside_any_source=np.zeros(5, bool),
        )
        labels = np.array([7, 7, 8, 8, -1])
        nodes = [
            dict(
                node_id=f"e0001:g{g}",
                event=1,
                time=0.1,
                group=g,
                segment_id=s,
                previous_group=None,
                inherited=False,
            )
            for g, s in ((7, 0), (8, 1))
        ]
        rows, accounting = event_rows(catalog, labels, nodes, 1)

        self.assertEqual(rows[0]["median_mach"], 3.0)
        self.assertEqual(rows[1]["median_mach"], None)
        self.assertEqual(rows[1]["invalid_mach_samples"], 2)
        self.assertEqual(accounting["retained_samples"], 4)
        self.assertEqual(accounting["unretained_samples"], 1)
        self.assertTrue(all(r["upstream_source_overlaps"] == 0 for r in rows))

    def test_display_reveals_only_past_measurements_and_does_not_join_ids(self):
        rows = [
            dict(event=1, segment_id=0),
            dict(event=2, segment_id=0),
            dict(event=3, segment_id=1),
        ]

        self.assertEqual(visible_history(rows, 0), {})
        self.assertEqual(visible_history(rows, 1), {0: rows[:1]})
        self.assertEqual(visible_history(rows, 3), {0: rows[:2], 1: rows[2:]})
        before = segment_color(0)
        for i in range(100):
            segment_color(i)

        self.assertEqual(segment_color(0), before)
        self.assertNotEqual(segment_color(0), segment_color(1))
        self.assertEqual(segment_color(-1), segment_color(-2))


if __name__ == "__main__":
    unittest.main()
