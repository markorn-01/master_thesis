"""Scientific accounting and missing-data checks for turbulence history review."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.turbulence.review_evolution import load_evolution


class TurbulenceEvolutionReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "online").mkdir()
        self.times = [0.0, 0.1, 0.2]
        metadata = dict(
            status="complete",
            periodic_analysis=True,
            mhd=False,
            winds=False,
            requested_times=self.times,
            actual_times=self.times,
            num_cells=16,
            backend="cpu",
            turnover_time=0.25,
        )
        (self.root / "metadata.json").write_text(json.dumps(metadata))
        self.flow = []
        self.shocks = []
        for i, time in enumerate(self.times):
            self.flow.append(
                dict(
                    time=time,
                    mass=2.0,
                    density_min=0.5,
                    density_max=2.0,
                    pressure_min=1.0,
                    pressure_max=2.0,
                    internal_energy=3.0 + i,
                    kinetic_energy=float(i),
                    velocity_rms=float(i),
                    rms_local_mach=float(i),
                )
            )
            row = dict(
                time=time,
                surface_cells_all=3 if i else 0,
                surface_cells_outside_injection=3 if i else 0,
                sample_positions_unknown=0,
            )
            for prefix, count, value in (("mach", 2, 2.0), ("density_jump", 1, 3.0)):
                row.update(
                    {
                        prefix + "_valid_count": count if i else 0,
                        prefix + "_invalid_count": 3 - count if i else 0,
                        prefix + "_underflow": 0,
                        prefix + "_overflow": 0,
                    }
                )
                row.update(
                    {
                        prefix + "_" + key: value if i else np.nan
                        for key in ("p16", "median", "p84")
                    }
                )
            self.shocks.append(row)
            np.savez_compressed(
                self.root / "online" / f"histograms_{i:04d}.npz",
                time=time,
                mach_edges=[0.0, 1.0, 3.0],
                mach_counts=np.array([0, 2 if i else 0], dtype=int),
                density_jump_edges=[0.0, 2.0, 4.0],
                density_jump_counts=np.array([0, 1 if i else 0], dtype=int),
            )
        self.write_tables()

    def write_tables(self):
        for name, rows in (
            ("flow_history.csv", self.flow),
            ("history.csv", self.shocks),
        ):
            with (self.root / "online" / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def test_records_coverage_and_time_without_claiming_stationarity(self):
        _, _, summary = load_evolution(self.root)

        self.assertEqual(summary["events"], 3)
        self.assertAlmostEqual(summary["nominal_driving_times_elapsed"], 0.8)
        self.assertEqual(summary["internal_energy_change"], 2.0)
        self.assertEqual(summary["final"]["surface_samples"], 3)
        self.assertEqual(summary["final"]["mach_valid_samples"], 2)
        self.assertEqual(summary["final"]["density_jump_valid_samples"], 1)
        self.assertEqual(summary["final"]["mach_median"], 2.0)
        self.assertFalse(summary["stationarity_assessed"])

    def test_zero_samples_must_not_be_reported_as_zero_mach(self):
        self.shocks[0]["mach_median"] = 0.0
        self.write_tables()
        with self.assertRaisesRegex(ValueError, "percentiles"):
            load_evolution(self.root)

    def test_histogram_counts_must_account_for_valid_samples(self):
        np.savez_compressed(
            self.root / "online/histograms_0001.npz",
            time=0.1,
            mach_edges=[0.0, 1.0, 3.0],
            mach_counts=[0, 3],
            density_jump_edges=[0.0, 2.0, 4.0],
            density_jump_counts=[0, 1],
        )
        with self.assertRaisesRegex(ValueError, "account for valid"):
            load_evolution(self.root)

    def test_flow_and_shock_events_must_match(self):
        self.shocks[1]["time"] = 0.11
        self.write_tables()
        with self.assertRaisesRegex(ValueError, "event times"):
            load_evolution(self.root)

    def test_bad_gas_is_not_hidden_by_good_shock_statistics(self):
        self.flow[1]["pressure_min"] = -0.01
        self.write_tables()
        with self.assertRaisesRegex(ValueError, "nonpositive gas"):
            load_evolution(self.root)

    def test_mass_drift_uses_existing_flow_health_threshold(self):
        self.flow[1]["mass"] = 2.01
        self.write_tables()
        with self.assertRaisesRegex(ValueError, "mass drift"):
            load_evolution(self.root)


if __name__ == "__main__":
    unittest.main()
