"""Known-motion controls for comparing two cadences on identical endpoint data."""
import copy
import unittest

import numpy as np

from experiments.turbulence.compare_tracking_cadence import (
    cadence_indices, cadence_plan, common_endpoints, match_selected, summarize_endpoints)


def moving_plane(xs, *, reversed_normal_at=None, empty_at=None):
    frames = []
    for i, x in enumerate(xs):
        p = np.array([[x % 1., y, .5] for y in (.2, .4, .6)])
        n = np.tile([1., 0, 0], (len(p), 1))
        if i == reversed_normal_at:n *= -1
        if i == empty_at:p, n = p[:0], n[:0]
        frames.append(dict(time=i*.00625, positions=p, normals=n,
            periodic_labels=np.full(len(p), 10+i, dtype=int), box=np.ones(3), dx=1/32))
    return frames


class TrackingCadenceTests(unittest.TestCase):
    def test_plan_changes_only_sampling_and_coarse_sequence_is_selected_not_evolved(self):
        p = cadence_plan()
        self.assertEqual((p['num_cells'], p['num_analysis'], p['coarse_events']), (32, 81, 21))
        self.assertEqual((p['dense_interval'], p['coarse_interval']), (.00625, .025))
        self.assertEqual(p['gates_physical'], [1.5/64, 2.5/64])
        self.assertFalse(p['coarse_simulation_run'])
        self.assertFalse(p['mhd']);self.assertFalse(p['winds'])

    def test_selection_has_identical_start_end_and_every_fourth_actual_event(self):
        times = np.linspace(0, .5, 81, dtype=np.float32)
        dense, coarse = cadence_indices(times, 4)
        self.assertEqual(dense, list(range(81)))
        self.assertEqual(coarse, list(range(0, 81, 4)))
        self.assertEqual(coarse[-1], dense[-1])
        for bad, stride in ((times[:-1], 4), (times, 1), (times, 2.5),
                            (times[::-1], 4), ([0., .1, np.nan, .3, .4], 4),
                            ([0., .1, .2, .3, .5], 4)):
            with self.assertRaises(ValueError):cadence_indices(bad, stride)

    def test_dense_known_motion_crosses_seam_and_recovers_common_endpoint_link(self):
        # Each displacement=.0075 passes both gates. Total=.03 passes only the larger gate.
        frames = moving_plane([.985, .9925, 1., 1.0075, 1.015])
        original = copy.deepcopy(frames)
        dense = match_selected(frames, list(range(5)))
        coarse = match_selected(frames, [0, 4])
        rows = common_endpoints(dense, coarse, frames)
        self.assertEqual(rows[0]['dense_chain_pairs'], [(10, 14)])
        self.assertEqual(rows[0]['coarse_direct_pairs'], [])
        self.assertEqual(coarse['summary']['gate_specific_relationships'], 1)
        summary = summarize_endpoints(rows)
        self.assertEqual(summary['dense_only_connections'], 1)
        self.assertEqual(summary['dense_common_child_fraction'], 1.)
        self.assertEqual(summary['coarse_common_child_fraction'], 0.)
        self.assertEqual(summary['finding'], 'more_common_endpoint_continuations_with_dense_sampling')
        for a, b in zip(original, frames):
            for key in ('positions', 'normals', 'periodic_labels', 'box'):
                np.testing.assert_array_equal(a[key], b[key])

    def test_denser_sampling_does_not_automatically_claim_improvement(self):
        # Identical endpoints, but opposite normal in between breaks the fine chain.
        frames = moving_plane([.4]*5, reversed_normal_at=2)
        dense = match_selected(frames, list(range(5)))
        coarse = match_selected(frames, [0, 4])
        rows = common_endpoints(dense, coarse, frames)
        self.assertEqual(rows[0]['dense_chain_pairs'], [])
        self.assertEqual(rows[0]['coarse_direct_pairs'], [(10, 14)])
        summary = summarize_endpoints(rows)
        self.assertEqual(summary['coarse_only_connections'], 1)
        self.assertEqual(summary['finding'], 'fewer_common_endpoint_continuations_with_dense_sampling')

    def test_empty_intermediate_frame_prevents_dense_gap_bridging(self):
        frames = moving_plane([.4]*5, empty_at=2)
        dense = match_selected(frames, list(range(5)))
        coarse = match_selected(frames, [0, 4])
        self.assertEqual(common_endpoints(dense, coarse, frames)[0]['dense_chain_pairs'], [])

    def test_slow_known_motion_agrees_at_identical_endpoints_despite_distinct_local_labels(self):
        frames = moving_plane([.4, .401, .402, .403, .404])
        dense = match_selected(frames, list(range(5)))
        coarse = match_selected(frames, [0, 4])
        rows = common_endpoints(dense, coarse, frames)
        self.assertEqual(rows[0]['common_pairs'], [(10, 14)])
        self.assertEqual(summarize_endpoints(rows)['finding'], 'same_connections_at_common_endpoints')
        self.assertAlmostEqual(dense['summary']['longest_accepted_duration'], .025)
        self.assertAlmostEqual(coarse['summary']['longest_accepted_duration'], .025)
        # Different raw event/link counts need not mean different endpoint continuity.
        self.assertNotEqual(dense['summary']['inherited_child_observations'],
                            coarse['summary']['inherited_child_observations'])

    def test_empty_catalogs_have_missing_fraction_not_fabricated_zero_measurement(self):
        frames = moving_plane([.4]*5)
        for f in frames:
            f['positions'] = f['positions'][:0];f['normals'] = f['normals'][:0]
            f['periodic_labels'] = f['periodic_labels'][:0]
        dense = match_selected(frames, list(range(5)))
        coarse = match_selected(frames, [0, 4])
        s = summarize_endpoints(common_endpoints(dense, coarse, frames))
        self.assertIsNone(s['dense_common_child_fraction'])
        self.assertIsNone(s['coarse_common_child_fraction'])

    def test_changed_endpoint_group_membership_is_rejected(self):
        frames = moving_plane([.4]*5)
        dense = match_selected(frames, list(range(5)))
        coarse = match_selected(frames, [0, 4])
        coarse['graph']['nodes'][-1]['group'] = 99
        with self.assertRaises(AssertionError):common_endpoints(dense, coarse, frames)


if __name__ == '__main__':
    unittest.main()
