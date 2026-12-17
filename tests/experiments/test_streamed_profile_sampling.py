"""One-at-a-time candidates preserve the original profile selection contract."""

from functools import partial
from pathlib import Path
import subprocess
import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from astronomix._physics_modules._shock_finder._shock_zones import (
    get_profile_aware_post_pre_shock_values,
)


class StreamedProfileSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        path = "astronomix/_physics_modules/_shock_finder/_shock_zones.py"
        source = subprocess.check_output(
            ["git", "show", f"5f9d1f74529f1256304d7f6f2039a91b1839a1ee:{path}"],
            cwd=root,
        )
        module = types.ModuleType("original_profile_sampler")
        exec(compile(source, path, "exec"), module.__dict__)
        cls.reference = staticmethod(module.get_profile_aware_post_pre_shock_values)

    def compare(self, direction, zones, pressure, density, **kwargs):
        args = tuple(jnp.asarray(x) for x in (direction, zones, pressure, density))
        original = jax.jit(partial(self.reference, **kwargs))(*args)
        current = jax.jit(partial(get_profile_aware_post_pre_shock_values, **kwargs))(
            *args
        )

        for a, b in zip(current, original):
            if a.dtype.kind == "b":
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8, equal_nan=True)
        return current, original

    def test_random_oblique_profiles_and_offset_coordinates(self):
        rng = np.random.default_rng(42)
        for shape in ((11, 13), (10, 12, 14)):
            normals = rng.normal(size=(len(shape), *shape)).astype(np.float32)
            normals /= np.linalg.norm(normals, axis=0)[None]
            zones = rng.uniform(size=shape) > 0.6
            pressure = np.exp(rng.normal(size=shape)).astype(np.float32)
            density = np.exp(rng.normal(size=shape)).astype(np.float32)
            offset = normals * rng.uniform(-0.5, 0.5, shape).astype(np.float32)[None]
            for coordinates in (False, True):
                self.compare(
                    normals,
                    zones,
                    pressure,
                    density,
                    center_offsets=jnp.asarray(offset),
                    return_coordinates=coordinates,
                )

    def test_ties_single_candidate_and_all_invalid_fallback(self):
        shape = (8, 9, 10)
        normals = np.zeros((3, *shape), np.float32)
        normals[0] = 1
        pressure = np.ones(shape, np.float32)
        zones = np.zeros(shape, bool)
        for offsets in ((0.25,), (0.25, 0.25, 0.5, 1.5)):
            self.compare(
                normals,
                zones,
                pressure,
                pressure,
                outside_offsets=offsets,
                return_coordinates=True,
            )
        for bad in (0.0, -1.0, np.nan, np.inf):
            actual, _ = self.compare(
                normals,
                zones,
                pressure,
                np.full(shape, bad, np.float32),
                return_coordinates=True,
            )
            self.assertFalse(np.asarray(actual[4]).any())

    def test_opposing_normals_keep_the_same_candidate_limits(self):
        shape = (12, 8, 8)
        normals = np.zeros((3, *shape), np.float32)
        normals[0, :6] = 1
        normals[0, 6:] = -1
        pressure = np.ones(shape, np.float32)
        pressure[4:8] = 10
        zones = np.zeros(shape, bool)
        zones[3:9] = True
        self.compare(
            normals,
            zones,
            pressure,
            np.ones(shape, np.float32),
            return_coordinates=True,
        )


if __name__ == "__main__":
    unittest.main()
