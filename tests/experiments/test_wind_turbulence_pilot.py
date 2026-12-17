"""Scheduled source, periodic source geometry, and unchanged tracking controls."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from astronomix import get_helper_data
from astronomix._modules._stellar_wind.stellar_wind import _wind_injection
from experiments.turbulence.run_wind_pilot import (
    argument_parser,
    build_problem,
    source_history,
)
from experiments.turbulence.wind_integration import (
    wind_catalog,
    validate_wind_catalog,
    WindStreamingShockHistory,
    WindTrackingProducts,
    WindPilotWriter,
)
from experiments.turbulence.streaming_history import PeriodicStreamingShockHistory
from experiments.turbulence.tracking_products import verify_saved_replay, load_delta

from tests.experiments.test_periodic_tracking_runner import periodic_fields


class WindTurbulencePilotTests(unittest.TestCase):
    def args(self, *extra):
        return argument_parser().parse_args(
            [
                "--num-cells",
                "16",
                "--wind-radius",
                ".125",
                "--wind-start",
                ".0075",
                "--t-end",
                ".025",
                "--num-analysis",
                "5",
                *extra,
            ]
        )

    def catalog(self, t=0.0, start=0.0):
        centers, fields = periodic_fields()
        # All 20 surfaces lie outside this source; their actual upstream query
        # positions lie inside. This deliberately distinguishes surface
        # selection from endpoint contamination and preserves a retained group.
        coordinates = list(fields)
        source = (0.62, 0.35, 0.35)
        query = np.asarray(source)[:, None, None, None] / (1 / 16) + 16 - 0.5
        coordinates[12] = np.broadcast_to(query, fields[12].shape).copy()
        return wind_catalog(
            t, coordinates, centers, 1 / 16, (1, 1, 1), source, 0.10, start
        )[0]

    def test_build_uses_one_scheduled_source_and_records_discrete_not_nominal_budget(
        self,
    ):
        state, config, params, registry, centers, budget = build_problem(self.args())

        self.assertFalse(config.mhd)
        self.assertTrue(config.source_term_aware_timestep)
        self.assertEqual(
            config.wind_config.source_start_times, (float(np.float32(0.0075)),)
        )
        self.assertEqual(config.wind_config.source_positions, ((0.5, 0.5, 0.5),))
        count = np.count_nonzero(
            np.linalg.norm(centers - 0.5, axis=-1) <= 0.125 - 1 / 32
        )

        self.assertEqual(budget["injection_cell_count"], count)
        self.assertAlmostEqual(
            budget["discrete_mass_rate"],
            0.1 * count / 16**3 / (4 * np.pi * 0.125**3 / 3),
        )
        self.assertAlmostEqual(
            budget["prescribed_discrete_mechanical_power"],
            50 * budget["discrete_mass_rate"],
        )

    def test_bad_activation_empty_mask_and_source_touching_periodic_cut_are_rejected(
        self,
    ):
        for flags in (
            ["--wind-start", "0"],
            ["--wind-start", ".025"],
            ["--wind-mass-rate", "0"],
            ["--wind-radius", ".1"],
            ["--wind-position", ".05", ".5", ".5"],
            ["--wind-radius", ".0625"],
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                build_problem(self.args(*flags))

    def test_existing_injector_is_exactly_inactive_before_start_and_adds_expected_mass(
        self,
    ):
        state, config, params, registry, _, budget = build_problem(self.args())
        helper = get_helper_data(config)
        dt = jnp.asarray(0.0005)
        before = _wind_injection(
            state, dt, config, params, helper, registry, current_time=jnp.asarray(0.007)
        )

        np.testing.assert_array_equal(before, state)
        after = np.asarray(
            _wind_injection(
                state,
                dt,
                config,
                params,
                helper,
                registry,
                current_time=jnp.asarray(0.0075),
            )
        )
        delta = (after - np.asarray(state))[registry.density_index]

        self.assertGreater(float(delta.max()), 0)
        np.testing.assert_allclose(
            delta.sum() / 16**3 / float(dt), budget["discrete_mass_rate"], rtol=2e-4
        )

    def test_catalog_only_excludes_source_surface_points_after_activation(self):
        centers, fields = periodic_fields()
        before, total = wind_catalog(
            0.0, fields, centers, 1 / 16, (1, 1, 1), (0.5, 0.35, 0.35), 0.125, 0.1
        )
        after, _ = wind_catalog(
            0.1, fields, centers, 1 / 16, (1, 1, 1), (0.5, 0.35, 0.35), 0.125, 0.1
        )

        self.assertEqual(len(before["positions"]), total)
        self.assertLess(len(after["positions"]), total)
        self.assertFalse(before["upstream_inside_any_source"].any())
        validate_wind_catalog(before)
        validate_wind_catalog(after)

    def test_endpoint_flags_preserved_and_false_overlap_flags_rejected(self):
        catalog = self.catalog()

        self.assertTrue(catalog["upstream_inside_any_source"].all())
        validate_wind_catalog(catalog)
        bad = copy.deepcopy(catalog)
        bad["upstream_inside_any_source"][0] = False
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_wind_catalog(bad)
        bad = copy.deepcopy(catalog)
        bad["source_active"][0] = False
        with self.assertRaisesRegex(ValueError, "activation"):
            validate_wind_catalog(bad)
        with self.assertRaises(ValueError):
            PeriodicStreamingShockHistory().push(catalog)
        tracker = WindStreamingShockHistory(support_backend="batched")
        delta = tracker.push(catalog)

        self.assertEqual(delta["group_statistics"][0]["upstream_source_overlaps"], 20)
        self.assertEqual(delta["accounting"]["all_upstream_source_overlaps"], 20)
        tracker.finish()

    def test_live_writer_never_reads_catalogs_and_reference_replay_preserves_overlaps(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "online").mkdir()
            (root / "offline_reference").mkdir()
            writer = WindTrackingProducts(
                root / "online/tracking", support_backend="batched"
            )
            for i, t in enumerate((0.0, 0.01)):
                catalog = self.catalog(t)
                with patch(
                    "numpy.load",
                    side_effect=AssertionError(
                        "live tracking must not read saved catalogs"
                    ),
                ):
                    writer.receive(catalog)
                for side in ("online", "offline_reference"):
                    np.savez_compressed(
                        root / side / f"surfaces_{i:04d}.npz", **catalog
                    )
            writer.close()
            result = verify_saved_replay(root, _products_type=WindTrackingProducts)
            self.assertTrue(result["passed"])
            self.assertEqual(result["replay_support_backend"], "reference")
            self.assertEqual(
                load_delta(root / "online/tracking", 1)["group_statistics"][0][
                    "upstream_source_overlaps"
                ],
                20,
            )

    def test_prescribed_budget_starts_at_zero_without_claiming_constant_total_mass(
        self,
    ):
        rows = source_history([0.0, 0.1, 0.2], 0.1, 0.02, 5.0, 1.0)

        self.assertEqual([r["expected_mass"] for r in rows], [1.0, 1.0, 1.002])
        self.assertEqual(
            [r["prescribed_accumulated_mechanical_input"] for r in rows],
            [0.0, 0.0, 0.5],
        )

    def test_activation_flags_use_the_same_precision_as_the_solver_gate(self):
        args = self.args("--wind-start", ".01")
        _, config, _, _, _, budget = build_problem(args)
        start = config.wind_config.source_start_times[0]

        self.assertEqual(start, float(np.float32(0.01)))
        self.assertLess(start, 0.01)  # Host decimal comparison alone would be wrong.
        rows = source_history([start], start, budget["discrete_mass_rate"], 5.0, 1.0)

        self.assertTrue(rows[0]["source_active"])
        self.assertEqual(rows[0]["expected_mass"], 1.0)


if __name__ == "__main__":
    unittest.main()
