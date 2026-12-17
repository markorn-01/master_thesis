"""Four-source activation, budget controls and unchanged live/replay rules."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.turbulence.four_wind_integration import (
    FourWindEnergyProducts,
    FourWindPilotWriter,
    four_wind_catalog,
    validate_four_wind_catalog,
)
from experiments.turbulence.four_wind_setup import (
    check_baseline,
    discrete_budget,
    source_history,
    centered_mass,
    build_problem,
)
from experiments.turbulence.run_four_wind_pilot import (
    argument_parser,
    compare_source_planes,
)
from experiments.turbulence.tracking_products import verify_saved_replay
from experiments.turbulence.wind_energy_products import (
    load_energy_event,
    verify_energy_products,
)
from experiments.turbulence.wind_integration import validate_wind_catalog
from experiments.turbulence.animate_spatial import validate_catalog
from experiments.turbulence.run_hydro_pilot import FLOW_NAMES
from experiments.wind_bubble.four_bubble_setup import SOURCES

from tests.experiments.test_periodic_tracking_runner import periodic_fields


STRENGTHS = (1.5, 1.0, 0.75, 0.75)
STARTS = (0.05, 0.06, 0.07, 0.08)


def catalog(time):
    centers, fields = periodic_fields()
    return four_wind_catalog(
        time, fields, centers, 1 / 16, (1, 1, 1), SOURCES, 0.0625, STARTS, STRENGTHS
    )[0]


def centers(n):
    return np.stack(
        np.meshgrid(*([(np.arange(n) + 0.5) / n] * 3), indexing="ij"), axis=-1
    )


class FourWindTurbulenceTests(unittest.TestCase):
    def test_centered_mass_matches_host_reference_for_nearly_uniform_density(self):
        import jax
        import jax.numpy as jnp

        rng = np.random.default_rng(42)
        density = (1.0 + rng.normal(0, 0.001, (32, 32, 32))).astype(np.float32)
        expected = density.sum(dtype=np.float64) / 32**3
        measured = jax.jit(lambda x: centered_mass(x, 1 / 32))(jnp.asarray(density))

        self.assertAlmostEqual(float(measured), expected, places=7)

    def test_baseline_and_final_configuration_are_explicit(self):
        self.assertEqual(check_baseline(), "27763732624fdd84fbae9a728f03a615ed03cadb")
        args = argument_parser().parse_args([])

        self.assertEqual(
            (args.num_cells, args.num_analysis, args.t_end, args.pressure),
            (32, 73, 0.45, 0.5),
        )
        self.assertEqual(args.source_start_times, [0.25, 0.27, 0.29, 0.31])
        self.assertEqual(args.source_strengths, list(STRENGTHS))
        self.assertTrue(args.track_shocks and args.periodic_analysis)
        self.assertEqual(args.support_backend, "batched")

    def test_control_matches_actual_per_source_budget(self):
        a = discrete_budget(centers(32), 1 / 32, 0.0625, 0.1, 10, STRENGTHS)
        reference = dict(
            catalog_schema=6,
            source_positions=SOURCES,
            source_strengths=STRENGTHS,
            injection_radius=0.0625,
            wind_terminal_velocity=10,
            **a,
        )
        unmatched = discrete_budget(centers(64), 1 / 64, 0.0625, 0.1, 10, STRENGTHS)
        matched = discrete_budget(
            centers(64), 1 / 64, 0.0625, 0.1, 10, STRENGTHS, reference=reference
        )

        self.assertFalse(
            np.allclose(a["discrete_mass_rates"], unmatched["discrete_mass_rates"])
        )
        np.testing.assert_allclose(
            a["discrete_mass_rates"], matched["discrete_mass_rates"], rtol=1e-14
        )
        np.testing.assert_allclose(
            a["prescribed_discrete_mechanical_powers"],
            matched["prescribed_discrete_mechanical_powers"],
            rtol=1e-14,
        )
        wrong = dict(reference, source_strengths=[1] * 4)
        with self.assertRaises(ValueError):
            discrete_budget(
                centers(64), 1 / 64, 0.0625, 0.1, 10, STRENGTHS, reference=wrong
            )

    def test_only_active_sources_exclude_samples_and_endpoint_queries(self):
        c, fields = periodic_fields()
        for time, count in ((0.0, 0), (0.05, 1), (0.06, 2), (0.07, 3), (0.08, 4)):
            out = catalog(time)
            validate_four_wind_catalog(out)
            self.assertEqual(int(out["source_active"].sum()), count)
        # Put a known upstream query inside source 1. Its surface position stays
        # outside the sphere; activation changes the measurement flag only.
        changed = list(fields)
        query = np.empty_like(fields[12])
        query[:] = (np.array(SOURCES[0]) * 16 + 15.5)[:, None, None, None]
        changed[12] = query
        before = four_wind_catalog(
            0.04, changed, c, 1 / 16, (1, 1, 1), SOURCES, 0.0625, STARTS, STRENGTHS
        )[0]
        after = four_wind_catalog(
            0.05, changed, c, 1 / 16, (1, 1, 1), SOURCES, 0.0625, STARTS, STRENGTHS
        )[0]
        validate_four_wind_catalog(before)
        validate_four_wind_catalog(after)
        self.assertFalse(before["upstream_inside_any_source"].any())
        self.assertTrue(after["upstream_inside_sources"][:, 0].all())
        self.assertFalse(after["upstream_inside_sources"][:, 1:].any())
        damaged = copy.deepcopy(after)
        damaged["upstream_inside_any_source"][:] = False
        with self.assertRaises(ValueError):
            validate_four_wind_catalog(damaged)
        # Source-free/single-wind paths must not silently accept the new schema.
        with self.assertRaises(ValueError):
            validate_catalog(after, 0.05)
        with self.assertRaises(ValueError):
            validate_wind_catalog(after)
        # A larger active radius removes the source-overlapping surface points.
        early = four_wind_catalog(
            0.04, fields, c, 1 / 16, (1, 1, 1), SOURCES, 0.125, STARTS, STRENGTHS
        )[0]
        late = four_wind_catalog(
            0.05, fields, c, 1 / 16, (1, 1, 1), SOURCES, 0.125, STARTS, STRENGTHS
        )[0]

        self.assertLess(len(late["positions"]), len(early["positions"]))
        validate_four_wind_catalog(late)

    def test_live_hook_and_reference_replay_preserve_energy_and_planes(self):
        c, fields = periodic_fields()
        metrics = np.ones(len(FLOW_NAMES))
        planes = np.ones((4, 5, 16, 16))
        planes[:, 2:] = 0
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for side in ("online", "offline_reference"):
                w = FourWindPilotWriter(
                    root / side,
                    c,
                    1 / 16,
                    (1, 1, 1),
                    SOURCES,
                    0.0625,
                    STARTS,
                    STRENGTHS,
                    track=side == "online",
                )
                with patch(
                    "numpy.load",
                    side_effect=AssertionError(
                        "live path must not read saved catalogs"
                    ),
                ):
                    w.receive(0.0, metrics, *fields, planes)
                    w.receive(0.01, metrics, *fields, planes)
                w.close()
            self.assertTrue(
                compare_source_planes(root, [0.0, 0.01])["source_planes_exact"]
            )
            tracking = verify_saved_replay(root, _products_type=FourWindEnergyProducts)
            self.assertTrue(tracking["passed"])
            energy = verify_energy_products(root)
            self.assertTrue(energy["passed"] and energy["energy_full_records_exact"])
            self.assertEqual(energy["compared_energy_group_observations"], 2)
            row = load_energy_event(root / "online/tracking/energy", 1)[0]
            self.assertAlmostEqual(
                row["cumulative_usable_surface_energy"], 0.01 * 20 / 16**2
            )
            with np.load(root / "online/source_planes_0001.npz") as data:
                np.testing.assert_array_equal(
                    data["actual_coordinates"], [6.5 / 16, 10.5 / 16] * 2
                )
            p = root / "offline_reference/source_planes_0001.npz"
            with np.load(p) as data:
                damaged = dict(data)
            damaged["fields"] = damaged["fields"] + 1
            np.savez_compressed(p, **damaged)
            with self.assertRaises(AssertionError):
                compare_source_planes(root, [0.0, 0.01])

    def test_mass_ledger_does_not_count_inactive_sources(self):
        rows = source_history(
            [0.0, 0.05, 0.065, 0.1], STARTS, [1, 2, 3, 4], [10, 20, 30, 40], 1.0
        )

        self.assertEqual([r["active_sources"] for r in rows], [0, 1, 2, 4])
        self.assertEqual(rows[1]["expected_mass"], 1.0)
        self.assertAlmostEqual(rows[2]["expected_mass"], 1.025)
        self.assertAlmostEqual(rows[-1]["expected_mass"], 1.3)
        self.assertAlmostEqual(rows[-1]["prescribed_accumulated_mechanical_input"], 3.0)

    def test_setup_uses_existing_four_source_ei_and_rejects_bad_activation(self):
        args = argument_parser().parse_args(
            [
                "--num-cells",
                "16",
                "--t-end",
                ".1",
                "--wind-radius",
                ".125",
                "--source-start-times",
                ".05",
                ".06",
                ".07",
                ".08",
            ]
        )
        _, config, _, _, _, budget = build_problem(args)

        self.assertEqual(config.wind_config.source_positions, SOURCES)
        self.assertEqual(len(config.wind_config.source_start_times), 4)
        self.assertTrue(all(x > 0 for x in budget["discrete_mass_rates"]))
        args.source_start_times[-1] = 0.1
        with self.assertRaises(ValueError):
            build_problem(args)


if __name__ == "__main__":
    unittest.main()
