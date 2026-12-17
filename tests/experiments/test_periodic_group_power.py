"""Known planar integrals, cyclic topology, disjoint rows and quality rules."""

import copy
import unittest

import numpy as np

from experiments.turbulence.periodic_group_power import (
    periodic_patches,
    group_measurements,
    translate_catalog,
)
from experiments.wind_bubble.group_power import (
    group_measurements as legacy_measurements,
)

from tests.experiments.test_group_power import plane, node


def periodic_plane(n=8, x=3, flux=2.0, axis=0):
    c = plane(n, x, flux)
    c["grid_indices"] = np.roll(c["grid_indices"], axis, axis=1)
    c["positions"] = (c["grid_indices"] + 0.5) / n
    c["normals"] = np.roll(c["normals"], axis, axis=1)
    c.update(grid_shape=np.full(3, n, dtype=int), periodic_box_size=np.ones(3))
    return c


def combine(a, b):
    count = len(a["positions"])
    out = {}
    for key, value in a.items():
        out[key] = (
            np.concatenate((value, b[key]))
            if isinstance(value, np.ndarray)
            and value.ndim
            and len(value) == count
            and key not in ("grid_shape", "periodic_box_size")
            else copy.deepcopy(value)
        )
    return out


def measure(c):
    return group_measurements(c, np.zeros(len(c["positions"]), int), [node(0, 0, 0)])[0]


class PeriodicGroupPowerTests(unittest.TestCase):
    def test_exact_axis_plane_area_and_power_on_every_axis_across_the_seam(self):
        for n in (4, 8, 16):
            for axis in (0, 1, 2):
                c = periodic_plane(n, x=0, axis=axis)
                for shift in (0, 1, n - 1):
                    delta = np.zeros(3, int)
                    delta[axis] = shift
                    row = measure(translate_catalog(c, delta))
                    self.assertAlmostEqual(row["area"], 1.0)
                    self.assertAlmostEqual(row["measured_power"], 2.0)
                    self.assertTrue(row["fully_usable"])

    def test_cyclic_adjacent_layers_count_once_but_opposing_normals_count_twice(self):
        a, b = periodic_plane(x=0), periodic_plane(x=7)
        c = combine(a, b)
        row = measure(c)

        self.assertAlmostEqual(row["area"], 1.0)
        self.assertEqual(row["unique_patches"], 64)
        self.assertEqual(row["duplicate_projected_samples"], 64)
        self.assertEqual(row["unresolved_cyclic_columns"], 0)
        b["normals"] *= -1
        self.assertAlmostEqual(measure(combine(a, b))["area"], 2.0)

    def test_separated_sheets_and_oblique_orientation_preserve_legacy_controls(self):
        c = combine(periodic_plane(x=1), periodic_plane(x=5))

        self.assertAlmostEqual(measure(c)["area"], 2.0)
        c = periodic_plane()
        c["normals"][:] = np.array([2.0, 1, 1]) / np.sqrt(6)
        now = measure(c)
        old = legacy_measurements(c, np.zeros(64, int), [node(0, 0, 0)])[0]
        for key in (
            "area",
            "measured_power",
            "flux_covered_area",
            "power_coverage_fraction",
            "unique_patches",
        ):
            self.assertEqual(now[key], old[key])

        self.assertAlmostEqual(now["area"], np.sqrt(6) / 2)

    def test_nonuniform_flux_normal_and_validity_select_same_original_rows_under_rolls(
        self,
    ):
        c = combine(periodic_plane(x=0), periodic_plane(x=7))
        rng = np.random.default_rng(42)
        c["normals"][:, 1:] = rng.uniform(-0.2, 0.2, (128, 2))
        c["thermalization_flux"] = rng.uniform(1, 8, 128)
        c["sample_positions_valid"][70] = False
        original = periodic_patches(
            c["grid_indices"], c["normals"], 1 / 8, c["grid_shape"]
        )
        baseline = measure(c)
        for axis in (0, 1, 2):
            for shift in range(8):
                delta = np.zeros(3, int)
                delta[axis] = shift
                moved = translate_catalog(c, delta)
                weights = periodic_patches(
                    moved["grid_indices"], moved["normals"], 1 / 8, moved["grid_shape"]
                )
                np.testing.assert_array_equal(weights["weights"], original["weights"])
                self.assertEqual(measure(moved), baseline)
        order = rng.permutation(128)
        moved = {
            k: v[order] if isinstance(v, np.ndarray) and v.ndim and len(v) == 128 else v
            for k, v in c.items()
        }
        result = measure(moved)
        for key in (
            "area",
            "measured_power",
            "flux_covered_area",
            "power_coverage_fraction",
        ):
            self.assertAlmostEqual(result[key], baseline[key], places=13)

    def test_full_cyclic_columns_are_unresolved_instead_of_arbitrarily_sampled(self):
        c = periodic_plane(n=4, x=0)
        for key in (
            "positions",
            "grid_indices",
            "normals",
            "thermalization_flux",
            "thermalization_flux_valid",
            "sampling_valid",
            "sample_positions_valid",
            "upstream_inside_any_source",
            "downstream_inside_any_source",
        ):
            c[key] = c[key][:4].copy()
        c["grid_indices"] = np.column_stack(
            (np.arange(4), np.zeros(4, int), np.zeros(4, int))
        )
        c["positions"] = (c["grid_indices"] + 0.5) / 4
        c["thermalization_flux"] = np.arange(1.0, 5.0)
        for shift in range(4):
            row = measure(translate_catalog(c, np.array([shift, 0, 0])))
            self.assertIsNone(row["area"])
            self.assertIsNone(row["measured_power"])
            self.assertEqual(row["unresolved_cyclic_samples"], 4)
            self.assertEqual(row["unresolved_cyclic_columns"], 1)
            self.assertFalse(row["area_geometry_complete"])
            self.assertFalse(row["fully_usable"])

    def test_quality_rules_match_phase5_and_zero_requires_explicit_validity(self):
        c = periodic_plane()
        c["upstream_inside_any_source"][0] = True
        c["downstream_inside_any_source"][1] = True
        c["sample_positions_valid"][2] = False
        c["thermalization_flux"][3] = np.nan
        row = measure(c)
        old = legacy_measurements(c, np.zeros(64, int), [node(0, 0, 0)])[0]

        self.assertAlmostEqual(row["measured_power"], 2 * 60 / 64)
        for key in (
            "measured_power",
            "area",
            "power_coverage_fraction",
            "source_overlap_samples",
            "unknown_endpoints",
        ):
            self.assertEqual(row[key], old[key])

        self.assertFalse(row["fully_usable"])
        c = periodic_plane(flux=0.0)

        self.assertEqual(measure(c)["measured_power"], 0.0)
        c["thermalization_flux_valid"][:] = False

        self.assertIsNone(measure(c)["measured_power"])

    def test_global_sample_ownership_is_disjoint_and_duplicate_cells_are_rejected(self):
        c = periodic_plane()
        labels = np.repeat([0, 1, -1, 2], 16)
        rows = group_measurements(c, labels, [node(0, g, g) for g in (0, 1, 2)])

        self.assertEqual(sum(r["surface_samples"] for r in rows), 64)
        self.assertAlmostEqual(sum(r["measured_power"] for r in rows), 2.0)
        self.assertIsNone(rows[-1]["segment_id"])
        bad = copy.deepcopy(c)
        bad["grid_indices"][1] = bad["grid_indices"][0]
        with self.assertRaises(ValueError):
            group_measurements(bad, labels, [node(0, g, g) for g in (0, 1, 2)])
        with self.assertRaises(ValueError):
            group_measurements(c, labels, [])

    def test_real_periodic_finder_planar_power_matches_independent_rh_heating(self):
        import jax
        from astronomix import get_helper_data
        from experiments.turbulence.audit_periodic_shocks import periodic_planar_state
        from experiments.wind_bubble.run_online_bubble import diagnostic_payload
        from experiments.wind_bubble.run_two_bubbles import make_catalog

        n = 16
        state, config, registry, rh = periodic_planar_state(n, mach=3.0)
        helper = get_helper_data(config)
        evaluate = jax.jit(
            lambda s: diagnostic_payload(
                s, config, registry, helper, sampling_quality=True, periodic=True
            )
        )
        compression = rh["density_ratio"]
        gamma = 5 / 3
        exact_flux = (
            (rh["pressure_ratio"] - compression**gamma)
            / (gamma - 1)
            * abs(rh["downstream_velocity"])
        )
        for shift in (0, n // 2, n // 2 + 1):
            moved = np.roll(np.asarray(state), shift, axis=1)
            fields = evaluate(moved)
            c, _ = make_catalog(
                0.0,
                fields[:10],
                np.asarray(helper.geometric_centers),
                1 / n,
                sources=(),
                periodic_box=(1, 1, 1),
                sample_coordinates=fields[10:13],
            )
            row = measure(c)
            self.assertAlmostEqual(row["area"], 1.0)
            np.testing.assert_allclose(row["measured_power"], exact_flux, rtol=2e-4)
            self.assertTrue(row["fully_usable"])


if __name__ == "__main__":
    unittest.main()
