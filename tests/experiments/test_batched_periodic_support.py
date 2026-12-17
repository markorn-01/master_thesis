"""Accelerated support must retain reference candidates, ties and thresholds."""

import copy
from functools import partial
import unittest

import numpy as np

from experiments.astrolink.event_tracking import _event_candidates
from experiments.astrolink.expanded_event_tracking import expanded_tracking
from experiments.turbulence.batched_support import (
    batched_expanded_tracking,
    batched_periodic_support,
)

from tests.experiments.test_periodic_event_tracking import plane


class BatchedPeriodicSupportTests(unittest.TestCase):
    def same_support(self, args, gate, box, chunk):
        reference = _event_candidates(*args, gate, periodic_box=box)
        fast = _event_candidates(
            *args,
            gate,
            periodic_box=box,
            _support_builder=partial(batched_periodic_support, chunk_rows=chunk),
        )
        self.assertEqual(reference, fast)
        self.assertEqual(list(reference[4]), list(fast[4]))
        for key in reference[4]:
            for a, b in zip(reference[4][key], fast[4][key]):
                self.assertEqual(list(a.items()), list(b.items()))

    def test_random_noncanonical_positions_negative_labels_and_chunk_boundaries(self):
        rng = np.random.default_rng(42)
        for case in range(5):
            p = rng.uniform(-1, 2, (41, 3))
            q = p + rng.normal(0, 0.015, p.shape)
            n = rng.normal(size=p.shape)
            m = n + rng.normal(0, 0.05, p.shape)
            a = rng.integers(-2, 3, len(p))
            b = rng.integers(-2, 3, len(p))
            args = [p, n, a, q, m, b]
            before = copy.deepcopy(args)
            for chunk in (1, 7, 256):
                self.same_support(args, 0.04, [1, 1, 1], chunk)
            for x, y in zip(args, before):
                np.testing.assert_array_equal(x, y)

    def test_normal_cutoff_adjacent_floats_use_reference_decisions(self):
        limit = np.cos(np.deg2rad(60.0))
        c = limit + np.arange(-12, 13) * np.finfo(float).eps
        p = np.column_stack(
            [
                np.full(len(c), 0.5),
                np.linspace(0.48, 0.52, len(c)),
                np.full(len(c), 0.5),
            ]
        )
        n = np.tile([1.0, 0, 0], (len(c), 1))
        m = np.column_stack([c, np.sqrt(1 - c * c), np.zeros(len(c))])
        args = [p, n, np.zeros(len(c), int), p.copy(), m, np.zeros(len(c), int)]
        for chunk in (1, 8, 256):
            self.same_support(args, 0.06, [1, 1, 1], chunk)

    def test_dense_repeated_neighbors_keep_group_and_sample_dictionary_order(self):
        rng = np.random.default_rng(13)
        p = rng.uniform(0.48, 0.52, (90, 3))
        q = rng.uniform(0.48, 0.52, (120, 3))
        n = np.tile([1.0, 0, 0], (len(p), 1))
        m = np.tile([1.0, 0, 0], (len(q), 1))
        a = rng.integers(-1, 3, len(p))
        b = rng.integers(-1, 3, len(q))
        for chunk in (1, 11, 256):
            self.same_support([p, n, a, q, m, b], 0.08, [1, 1, 1], chunk)

    def test_distance_gate_and_periodic_seam_boundary(self):
        p = np.array([[0.99, 0.5, 0.5]])
        distances = [0.02, np.nextafter(0.02, 0), np.nextafter(0.02, 1)]
        q = np.array([[0.01, 0.5 + d, 0.5] for d in distances])
        n = np.array([[1.0, 0, 0]])
        m = np.tile(n, (len(q), 1))
        self.same_support(
            [p, n, np.array([0]), q, m, np.zeros(len(q), int)],
            np.sqrt(0.02**2 + 0.02**2),
            [1, 1, 1],
            1,
        )

    def test_empty_appearance_disappearance_and_unretained_samples(self):
        p, n, a = plane(0.98)
        q, m, b = plane(0.02)
        empty = np.empty((0, 3))
        labels = np.empty(0, int)
        for args in (
            [empty, empty, labels, q, m, b],
            [p, n, a, empty, empty, labels],
            [p, n, np.full(len(a), -1), q, m, b],
        ):
            self.same_support(args, 0.05, [1, 1, 1], 3)

    def test_combinations_separations_opposite_normals_and_ambiguous_parents(self):
        p = np.array(
            [
                [0.99, y, 0.4 + z * 0.01]
                for y in (0.1, 0.3, 0.5, 0.7, 0.9)
                for z in range(4)
            ]
        )
        q = p.copy()
        q[:, 0] = 0.01
        n = np.tile([1.0, 0, 0], (len(p), 1))
        pieces = np.repeat(np.arange(5), 4)
        one = np.full(len(p), 10)
        examples = (
            [p, n, pieces, q, n, one],
            [q, n, one, p, n, pieces],
            [p, n, pieces, q, -n, one],
            [
                np.vstack([p, p]),
                np.vstack([n, n]),
                np.repeat([0, 1], len(p)),
                q,
                n,
                np.zeros(len(q), int),
            ],
        )
        for args in examples:
            for cap in (3, 4, 5):
                reference = expanded_tracking(
                    *args, 0.04, periodic_box=[1, 1, 1], max_partners=cap
                )
                fast = batched_expanded_tracking(
                    *args, 0.04, periodic_box=[1, 1, 1], max_partners=cap, chunk_rows=7
                )
                self.assertEqual(reference, fast)

    def test_nonperiodic_path_delegates_and_invalid_arguments_stay_rejected(self):
        p, n, a = plane(0.4)
        q, m, b = plane(0.42)
        args = [p, n, a, q, m, b]

        self.assertEqual(
            expanded_tracking(*args, 0.05), batched_expanded_tracking(*args, 0.05)
        )
        for box in ([1, 1], [1, 0, 1], [np.nan, 1, 1]):
            with self.assertRaises(ValueError):
                batched_expanded_tracking(*args, 0.05, periodic_box=box)
        for chunk in (0, -1, 1.0, True):
            with self.assertRaises(ValueError):
                batched_expanded_tracking(
                    *args, 0.05, periodic_box=[1, 1, 1], chunk_rows=chunk
                )


if __name__ == "__main__":
    unittest.main()
