"""Animation alignment, no future reveal and no bridging excluded intervals."""

import copy
import unittest

import numpy as np

from experiments.turbulence.animate_live_energy import (
    visible_energy,
    frame_accounting,
    render,
)
from experiments.turbulence.review_periodic_energy import energy_links

from tests.experiments.test_periodic_group_energy import series


class LiveEnergyAnimationTests(unittest.TestCase):
    def test_histories_reveal_only_saved_events_and_never_ungrouped_energy(self):
        sequence, _ = series([(0.0, 2.0, 1.0), (0.1, 2.0, 1.0), (0.2, 4.0, 1.0)])
        sequence[1].append(dict(segment_id=None, event=1, time=0.1))
        before = copy.deepcopy(sequence)
        visible = visible_energy(sequence, 1)

        self.assertEqual(list(visible), [0])
        self.assertEqual([r["event"] for r in visible[0]], [0, 1])
        self.assertNotIn(sequence[2][0], visible[0])
        self.assertEqual(sequence, before)
        for index in (-1, 3):
            with self.assertRaises(ValueError):
                visible_energy(sequence, index)

    def test_displayed_samples_ids_and_statistics_must_match_exactly(self):
        sequence, _ = series([(0.0, 2.0, 1.0)])
        rows = sequence[0]
        frame = dict(time=0.0, segment_ids=np.zeros(64, int))
        result = frame_accounting(frame, rows, 0)

        self.assertEqual(result["displayed_samples"], 64)
        self.assertEqual(result["current_segments"], [0])
        self.assertEqual(result["table_segments"], [0])
        for bad in (
            dict(frame, time=0.1),
            dict(frame, segment_ids=np.ones(64, int)),
            dict(frame, segment_ids=np.zeros(63, int)),
        ):
            with self.assertRaises(ValueError):
                frame_accounting(bad, rows, 0)

    def test_visible_energy_links_leave_missing_endpoint_gaps(self):
        sequence, _ = series(
            [
                (0.0, 2.0, 1.0),
                (0.1, 2.0, 1.0),
                (0.2, 2.0, 0.0),
                (0.3, 4.0, 1.0),
                (0.4, 4.0, 1.0),
            ]
        )

        self.assertEqual(len(energy_links(visible_energy(sequence, 2)[0])), 1)
        self.assertEqual(len(energy_links(visible_energy(sequence, 3)[0])), 1)
        links = energy_links(visible_energy(sequence, 4)[0])

        self.assertEqual([link[0] for link in links], [[0.0, 0.1], [0.3, 0.4]])

    def test_gray_samples_are_counted_but_not_assigned_segment_histories(self):
        frame = dict(time=0.0, segment_ids=np.full(3, -1))
        rows = [
            dict(node_id=None, segment_id=None, event=0, time=0.0, surface_samples=3)
        ]
        result = frame_accounting(frame, rows, 0)

        self.assertEqual(result["ungrouped_samples"], 3)
        self.assertEqual(result["current_segments"], [])
        self.assertEqual(visible_energy([rows], 0), {})

    def test_invalid_fps_fails_before_reading_or_creating_files(self):
        for fps in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                render("unused input", "unused output", fps=fps)


if __name__ == "__main__":
    unittest.main()
