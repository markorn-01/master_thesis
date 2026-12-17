"""Optimized reductions preserve nearest support, cyclic patches and row order."""

import unittest

import numpy as np

from experiments.turbulence.batched_support import _first_seen_minima
from experiments.turbulence.periodic_group_power import periodic_patches


def enumerated_patches(indices, normals, dx, shape):
    """Independent per-sample predecessor enumeration, without encoded keys."""
    norm = np.linalg.norm(normals, axis=1)
    valid = np.isfinite(normals).all(axis=1) & np.isfinite(norm) & (norm > 0)
    unit = np.zeros_like(normals)
    unit[valid] = normals[valid] / norm[valid, None]
    dominant = np.argmax(abs(unit), axis=1)
    weights = np.full(len(indices), np.nan)
    unresolved = np.zeros(len(indices), bool)
    cyclic = set()
    for row in np.flatnonzero(valid):
        axis = int(dominant[row])
        transverse = [k for k in range(3) if k != axis]
        same = (
            valid
            & (dominant == axis)
            & ((unit[:, axis] >= 0) == (unit[row, axis] >= 0))
            & (indices[:, transverse] == indices[row, transverse]).all(axis=1)
        )
        if same.sum() == shape[axis]:
            unresolved[row] = True
            cyclic.add((axis, bool(unit[row, axis] >= 0), *indices[row, transverse]))
        elif not np.any(
            indices[same, axis] == (int(indices[row, axis]) - 1) % int(shape[axis])
        ):
            weights[row] = dx**2 / np.max(abs(unit[row]))
    return dict(
        weights=weights,
        representatives=np.isfinite(weights) & (weights > 0),
        geometry_valid=valid,
        unresolved_cyclic_samples=unresolved,
        unresolved_cyclic_columns=len(cyclic),
    )


class HostReductionTests(unittest.TestCase):
    def test_support_minima_preserve_first_encounter_order_and_exact_values(self):
        rng = np.random.default_rng(42)
        for count in (1, 19, 1000):
            parent = rng.integers(0, 4, count)
            child = rng.integers(0, 3, count)
            rows = rng.integers(0, 20, count)
            distance = rng.uniform(0, 0.1, count)
            expected = {}
            for p, c, r, d in zip(parent, child, rows, distance):
                key = (int(p), int(c), int(r))
                expected[key] = min(expected.get(key, float("inf")), float(d))
            selected, nearest = _first_seen_minima(parent, child, rows, distance)
            actual = {
                (int(parent[i]), int(child[i]), int(rows[i])): float(d)
                for i, d in zip(selected, nearest)
            }
            self.assertEqual(list(actual.items()), list(expected.items()))

    def test_patches_match_independent_enumeration_with_mixed_axes_and_bad_normals(
        self,
    ):
        rng = np.random.default_rng(7)
        for shape in (np.array([4, 4, 4]), np.array([7, 9, 11])):
            n = min(250, int(np.prod(shape)))
            selected = rng.choice(int(np.prod(shape)), n, replace=False)
            indices = np.column_stack(np.unravel_index(selected, shape))
            normals = rng.normal(size=indices.shape)
            normals[0] = 0
            normals[1] = np.nan
            normals[2] = [1, 1, 1]
            before = indices.copy(), normals.copy()
            for order in (np.arange(n), rng.permutation(n)):
                p, q = indices[order], normals[order]
                expected = enumerated_patches(p, q, 0.013, shape)
                actual = periodic_patches(p, q, 0.013, shape)
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])
            np.testing.assert_array_equal(indices, before[0])
            np.testing.assert_array_equal(normals, before[1])

    def test_patch_empty_and_full_rectangular_columns(self):
        shape = np.array([5, 7, 9])
        empty = periodic_patches(np.empty((0, 3), int), np.empty((0, 3)), 0.1, shape)

        self.assertEqual(empty["unresolved_cyclic_columns"], 0)
        for axis in range(3):
            indices = np.zeros((shape[axis], 3), int)
            indices[:, axis] = np.arange(shape[axis])
            normals = np.zeros_like(indices, dtype=float)
            normals[:, axis] = -2
            actual = periodic_patches(indices, normals, 0.1, shape)
            expected = enumerated_patches(indices, normals, 0.1, shape)
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])


if __name__ == "__main__":
    unittest.main()
