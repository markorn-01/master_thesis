"""Live host hook, opt-in routing, terminal failure and independent replay."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.turbulence.run_wind_energy_pilot import argument_parser, run
from experiments.turbulence.tracking_products import verify_saved_replay
from experiments.turbulence.wind_energy_products import (
    WindEnergyTrackingProducts,
    WindEnergyPilotWriter,
    load_energy_event,
    verify_energy_products,
)
from experiments.turbulence.wind_integration import wind_catalog

from tests.experiments.test_periodic_tracking_runner import periodic_fields


def catalog(time):
    centers, fields = periodic_fields()
    # Source remains away from these planar samples/endpoints before and after
    # activation, so the accepted continuation has nonzero usable power.
    return wind_catalog(
        time, fields, centers, 1 / 16, (1, 1, 1), (0.8, 0.8, 0.8), 0.125, 0.005
    )[0]


class WindEnergyProductsTests(unittest.TestCase):
    def test_flag_is_opt_in_and_old_runner_is_preserved(self):
        args = argument_parser().parse_args([])

        self.assertFalse(args.measure_group_energy)
        with patch(
            "experiments.turbulence.run_wind_energy_pilot.original_run",
            return_value="original",
        ) as old:
            self.assertEqual(run(args), "original")
            old.assert_called_once_with(args)
        args = argument_parser().parse_args(
            ["--measure-group-energy", "--no-track-shocks"]
        )
        with self.assertRaisesRegex(ValueError, "track-shocks"):
            run(args)

    def test_actual_primary_writer_hook_has_no_saved_catalog_reads(self):
        centers, fields = periodic_fields()
        with tempfile.TemporaryDirectory() as temporary:
            writer = WindEnergyPilotWriter(
                Path(temporary) / "online",
                centers,
                1 / 16,
                (1, 1, 1),
                (0.8, 0.8, 0.8),
                0.125,
                0.005,
                track=True,
            )
            from experiments.turbulence.run_hydro_pilot import FLOW_NAMES

            metrics = np.ones(len(FLOW_NAMES))
            with patch(
                "numpy.load",
                side_effect=AssertionError("live writer must not read saved files"),
            ):
                writer.receive(0.0, metrics, *fields)
                writer.receive(0.01, metrics, *fields)
            writer.close()
            path = writer.path / "tracking/energy"
            rows = load_energy_event(path, 1)
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["usable_surface_interval_valid"])
            self.assertAlmostEqual(rows[0]["measured_power"], 20 / 16**2)
            self.assertAlmostEqual(
                rows[0]["cumulative_usable_surface_energy"], 0.01 * 20 / 16**2
            )
            metadata = json.loads((path / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "complete")
            self.assertFalse(metadata["input_catalogs_read_from_disk"])
            self.assertIsNone(writer.primary.tracking.energy.accumulator)
            self.assertEqual(metadata["retained_geometry_bytes"], 0)

    def test_live_and_saved_replay_match_fresh_power_reduction_and_batch_integrals(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for side in ("online", "offline_reference"):
                (root / side).mkdir()
            writer = WindEnergyTrackingProducts(
                root / "online/tracking", support_backend="batched"
            )
            for event, time in enumerate((0.0, 0.01, 0.03)):
                current = catalog(time)
                before = copy.deepcopy(current)
                with patch(
                    "numpy.load",
                    side_effect=AssertionError("live energy must not read catalogs"),
                ):
                    writer.receive(current)
                for key in current:
                    np.testing.assert_equal(current[key], before[key])
                for side in ("online", "offline_reference"):
                    np.savez_compressed(
                        root / side / f"surfaces_{event:04d}.npz", **current
                    )
            writer.close()
            tracking = verify_saved_replay(
                root, _products_type=WindEnergyTrackingProducts
            )
            self.assertTrue(tracking["passed"])
            result = verify_energy_products(root)
            self.assertTrue(result["passed"])
            self.assertTrue(result["energy_full_records_exact"])
            self.assertEqual(result["compared_energy_events"], 3)
            self.assertEqual(result["compared_energy_group_observations"], 3)
            self.assertFalse(result["online_energy_catalogs_read_from_disk"])
            self.assertEqual(
                result["batch_check"]["checked_usable_surface_intervals"], 2
            )
            rows = load_energy_event(root / "online/tracking/energy", 2)
            self.assertAlmostEqual(
                rows[0]["cumulative_usable_surface_energy"], 0.03 * 20 / 16**2
            )

    def test_failed_or_aborted_hook_cannot_be_reported_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            writer = WindEnergyTrackingProducts(Path(temporary) / "failed")
            with patch.object(
                writer.energy, "_write_metadata", side_effect=OSError("disk failure")
            ):
                with self.assertRaises(OSError):
                    writer.receive(catalog(0.0))
            self.assertTrue(writer.failed)
            self.assertTrue(writer.energy.failed)
            with self.assertRaises(ValueError):
                writer.receive(catalog(0.01))
            writer.close()
            writer.close()
            self.assertEqual(writer.metadata["status"], "failed")
            self.assertEqual(writer.energy.metadata["status"], "failed")
            self.assertIsNone(writer.energy.accumulator)
            aborted = WindEnergyTrackingProducts(Path(temporary) / "aborted")
            aborted.receive(catalog(0.0))
            aborted.close(success=False)
            self.assertEqual(aborted.metadata["status"], "failed")
            self.assertEqual(aborted.energy.metadata["status"], "failed")

    def test_readback_rejects_modified_power_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for side in ("online", "offline_reference"):
                (root / side).mkdir()
            writer = WindEnergyTrackingProducts(root / "online/tracking")
            current = catalog(0.0)
            writer.receive(current)
            writer.close()
            for side in ("online", "offline_reference"):
                np.savez_compressed(root / side / "surfaces_0000.npz", **current)
            verify_saved_replay(root, _products_type=WindEnergyTrackingProducts)
            import gzip

            path = root / "online/tracking/energy/event_0000.json.gz"
            rows = load_energy_event(path.parent, 0)
            rows[0]["measured_power"] += 0.1
            with gzip.open(path, "wt") as stream:
                json.dump(rows, stream)
            with self.assertRaises(ValueError):
                verify_energy_products(root)


if __name__ == "__main__":
    unittest.main()
