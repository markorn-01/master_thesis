"""Postprocessing must preserve activation, mass input and saved group rows."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.turbulence.animate_wind_pilot import activation_state, preview_events
from experiments.turbulence.review_wind_pilot import review, validate_source_ledger
from experiments.turbulence.run_hydro_pilot import FLOW_NAMES
from experiments.turbulence.run_wind_pilot import source_history
from experiments.turbulence.tracking_products import verify_saved_replay
from experiments.turbulence.wind_integration import (
    WindPilotWriter,
    WindTrackingProducts,
)

from tests.experiments.test_periodic_tracking_runner import periodic_fields


def ledger(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class WindPilotReviewTests(unittest.TestCase):
    def test_source_ledger_checks_enabled_state_and_prescribed_mass_not_constant_mass(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.csv"
            times = [0.0, 0.1, 0.2]
            meta = dict(
                wind_start=0.1,
                discrete_mass_rate=0.02,
                prescribed_discrete_mechanical_power=5.0,
            )
            rows = source_history(times, 0.1, 0.02, 5.0, 1.0)
            ledger(path, rows)
            np.testing.assert_array_equal(
                validate_source_ledger(path, meta, times, 1.0), [1.0, 1.0, 1.002]
            )
            rows[1]["source_active"] = False
            ledger(path, rows)
            with self.assertRaisesRegex(ValueError, "activation"):
                validate_source_ledger(path, meta, times, 1.0)
            rows = source_history(times, 0.1, 0.02, 5.0, 1.0)
            rows[-1]["expected_mass"] = 1.0
            ledger(path, rows)
            with self.assertRaisesRegex(ValueError, "budget"):
                validate_source_ledger(path, meta, times, 1.0)

    def test_previews_include_last_off_activation_first_on_and_final(self):
        self.assertEqual(
            preview_events([0.0, 0.1, 0.2, 0.3, 0.4], 0.2), [0, 1, 2, 3, 4]
        )
        self.assertEqual(preview_events([0.0, 0.1, 0.2, 0.3, 0.4], 0.25), [0, 2, 3, 4])
        for times, start in (([0, 0.1, 0.1], 0.1), ([0, 0.1], 0.2)):
            with self.assertRaises(ValueError):
                preview_events(times, start)
        start = float(np.float32(0.7))

        self.assertEqual(activation_state(start, start), (True, 0.0))
        self.assertFalse(activation_state(np.nextafter(start, 0.0), start)[0])

    def fixture(self, root):
        centers, fields = periodic_fields()
        dx = 1 / 16
        start = 0.01
        radius = 0.125
        position = (0.62, 0.35, 0.35)
        times = [0.0, 0.01, 0.02]
        count = int(
            (
                np.linalg.norm(centers - np.asarray(position), axis=-1)
                <= radius - dx / 2
            ).sum()
        )
        rate = 0.1 * count * dx**3 / (4 * np.pi * radius**3 / 3)
        power = 50 * rate
        meta = dict(
            status="complete",
            winds=True,
            mhd=False,
            periodic_analysis=True,
            catalog_schema=5,
            group_tracking_enabled=True,
            requested_times=times,
            actual_times=times,
            num_cells=16,
            wind_start=start,
            wind_position=position,
            injection_radius=radius,
            wind_mass_parameter=0.1,
            wind_terminal_velocity=10.0,
            injection_cell_count=count,
            discrete_mass_rate=rate,
            prescribed_discrete_mechanical_power=power,
            source_sha256={},
        )
        (root / "metadata.json").write_text(json.dumps(meta))
        source = source_history(times, start, rate, power, 1.0)
        for side in ("online", "offline_reference"):
            writer = WindPilotWriter(
                root / side,
                centers,
                dx,
                (1, 1, 1),
                position,
                radius,
                start,
                track=side == "online",
            )
            for i, t in enumerate(times):
                metrics = dict(
                    mass=source[i]["expected_mass"],
                    kinetic_energy=0.1,
                    internal_energy=1.5,
                    gas_energy=1.6,
                    density_min=1.0,
                    density_max=1.0,
                    pressure_min=1.0,
                    pressure_max=1.0,
                    velocity_rms=1.0,
                    rms_local_mach=1.0,
                    momentum_x=0.0,
                    momentum_y=0.0,
                    momentum_z=0.0,
                )
                writer.receive(t, np.asarray([metrics[k] for k in FLOW_NAMES]), *fields)
            writer.close()
        ledger(root / "source_history.csv", source)
        (root / "checks.json").write_text(json.dumps(dict(passed=True)))
        (root / "equivalence.json").write_text(
            json.dumps(dict(passed=True, final_gas_state_exact=True))
        )
        verify_saved_replay(root, _products_type=WindTrackingProducts)

    def test_full_saved_review_uses_wind_catalogs_and_keeps_source_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            data = review(root)
            self.assertTrue(data["summary"]["review_passed"])
            self.assertEqual(data["summary"]["events"], 3)
            self.assertEqual(data["summary"]["local_tracking_records_exact"], 3)
            self.assertEqual(data["summary"]["group_observations"], 3)
            self.assertFalse(data["frames"][0]["active"])
            self.assertTrue(data["frames"][1]["active"])
            self.assertEqual(len(data["frames"][-1]["segment_ids"]), 20)
            self.assertFalse(data["summary"]["source_ownership_established"])
            self.assertEqual(
                data["summary"]["primary_fields_checked"],
                data["summary"]["primary_fields_exact"],
            )

    def test_bad_ledger_is_rejected_even_when_recorded_gpu_checks_say_passed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with (root / "source_history.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            rows[-1]["expected_mass"] = "1.0"
            ledger(root / "source_history.csv", rows)
            with self.assertRaisesRegex(ValueError, "budget"):
                review(root)


if __name__ == "__main__":
    unittest.main()
