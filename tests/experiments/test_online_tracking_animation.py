"""Protect source membership and causal history in the online-tracker view."""
import copy
import unittest

import numpy as np

from experiments.turbulence.animate_tracked_run import bind_segments, frame_accounting
from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory
from tests.experiments.test_periodic_tracking_runner import plane_catalog


class OnlineTrackingAnimationTests(unittest.TestCase):
    def example(self):
        source = plane_catalog(0)
        delta = PeriodicStreamingShockHistory().push(source)
        frame = dict(time=float(source['time']), positions=source['positions'].copy(),
            slab=np.ones(len(source['positions']), dtype=bool))
        return frame, delta, delta['partition']['labels']

    def test_colors_preserve_sample_order_and_original_geometry(self):
        frame, delta, labels = self.example()
        positions = frame['positions'].copy(); before = labels.copy()
        ids = bind_segments(frame, delta, labels, 0)
        self.assertEqual(len(ids), 20)
        self.assertTrue(np.all(ids == delta['nodes'][0]['segment_id']))
        ids[:] = 99
        np.testing.assert_array_equal(labels, before)
        np.testing.assert_array_equal(frame['positions'], positions)

    def test_wrong_event_time_or_sample_count_is_rejected(self):
        frame, delta, labels = self.example()
        with self.assertRaises(ValueError):
            bind_segments(frame, delta, labels, 1)
        later = dict(frame, time=frame['time']+.01)
        with self.assertRaises(ValueError):
            bind_segments(later, delta, labels, 0)
        with self.assertRaises(ValueError):
            bind_segments(frame, delta, labels[:-1], 0)
        with self.assertRaises(ValueError):
            bind_segments(frame, delta, labels.astype(float), 0)

    def test_missing_group_or_wrong_statistics_cannot_relabel_the_display(self):
        frame, delta, labels = self.example()
        for part in ('nodes', 'group_statistics', 'accounting'):
            bad = copy.deepcopy(delta)
            if part == 'accounting':
                bad[part]['retained_samples'] -= 1
            elif part == 'nodes':
                bad[part] = []
            else:
                bad[part][0]['surface_samples'] -= 1
            with self.assertRaises(ValueError):
                bind_segments(frame, bad, labels, 0)

    def test_future_measurements_and_unaccepted_branches_are_not_shown(self):
        frame = dict(time=.1, positions=np.zeros((3, 3)), segment_ids=np.array([1, 1, -1]),
            slab=np.array([True, False, True]))
        rows = [dict(event=0, segment_id=1), dict(event=1, segment_id=1),
            dict(event=2, segment_id=1), dict(event=2, segment_id=2)]
        relations = [dict(status='shared', kind='combination', available_event=2),
            dict(status='distance_specific', kind='combination', available_event=1)]
        result = frame_accounting(frame, rows, relations, 1)
        self.assertEqual(result['visible_history_observations'], 2)
        self.assertEqual(result['available_shared_combinations'], 0)
        self.assertEqual(result['retained_samples'], 2)
        self.assertEqual(result['gray_samples'], 1)
        self.assertEqual(result['slab_samples'], 2)


if __name__ == '__main__':
    unittest.main()
