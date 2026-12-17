"""Known subset integrals, area/time coverage, missing intervals and branches."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.wind_bubble.group_power import (
    GroupEnergyAccumulator,
    GroupEnergyWriter,
)
from experiments.wind_bubble.streaming_products import check_group_energy_sequence
from tests.experiments.test_group_power import plane, node, delta, edge


def sequence(values):
    acc = GroupEnergyAccumulator()
    records = []
    previous = None

    for event, (time, flux, fraction) in enumerate(values):
        c = plane(time=time, flux=flux)
        c["thermalization_flux_valid"][int(64 * fraction) :] = False
        n = node(event, 0, 0, event > 0)
        edges = (
            []
            if previous is None
            else [edge("continuation", [previous], [n["node_id"]])]
        )
        records.append(acc.push(c, np.zeros(64, int), delta(event, time, [n], edges)))
        previous = n["node_id"]
    return records


class UsableSurfaceEnergyTests(unittest.TestCase):
    def test_half_surface_constant_flux_has_exact_energy_and_area_coverage(self):
        records = sequence([(0.0, 2.0, 0.5), (0.1, 2.0, 0.5), (0.3, 2.0, 0.5)])
        row = records[-1][0]
        self.assertIsNone(row["cumulative_measured_energy"])
        self.assertAlmostEqual(row["cumulative_usable_surface_energy"], 0.3)
        self.assertAlmostEqual(row["usable_surface_area_time"], 0.15)
        self.assertAlmostEqual(row["estimated_group_area_time"], 0.3)
        self.assertAlmostEqual(row["usable_surface_area_time_fraction"], 0.5)
        self.assertAlmostEqual(row["usable_surface_covered_duration"], 0.3)
        self.assertAlmostEqual(row["usable_surface_time_fraction"], 1.0)
        self.assertEqual(
            check_group_energy_sequence(records)["checked_usable_surface_intervals"], 2
        )

    def test_changing_area_integrates_measured_power_without_rescaling(self):
        records = sequence([(0.0, 2.0, 0.25), (0.2, 4.0, 0.75)])
        row = records[-1][0]

        # Endpoint measured powers are 0.5 and 3.0, not 2 and 4.
        self.assertAlmostEqual(row["cumulative_usable_surface_energy"], 0.35)
        self.assertAlmostEqual(row["usable_surface_area_time_fraction"], 0.5)
        self.assertNotAlmostEqual(row["cumulative_usable_surface_energy"], 0.6)
        self.assertFalse(row["interval_valid"])

    def test_missing_power_is_not_zero_and_zero_power_is_a_measurement(self):
        records = sequence(
            [(0.0, 2.0, 0.5), (0.1, 2.0, 0.0), (0.2, 0.0, 0.5), (0.3, 2.0, 1.0)]
        )
        self.assertFalse(records[1][0]["usable_surface_measurement_available"])
        self.assertIsNone(records[1][0]["measured_power"])
        self.assertTrue(records[2][0]["usable_surface_measurement_available"])
        self.assertEqual(records[2][0]["measured_power"], 0.0)
        self.assertFalse(records[2][0]["usable_surface_interval_valid"])

        last = records[-1][0]
        self.assertAlmostEqual(last["cumulative_usable_surface_energy"], 0.1)
        self.assertAlmostEqual(last["usable_surface_covered_duration"], 0.1)
        self.assertAlmostEqual(last["usable_surface_time_fraction"], 1 / 3)
        self.assertAlmostEqual(last["usable_surface_area_time_fraction"], 0.75)
        self.assertEqual(
            check_group_energy_sequence(records)["checked_usable_surface_intervals"], 1
        )

        missing = sequence([(0.0, 2.0, 0.0), (0.1, 2.0, 0.0)])
        self.assertIsNone(missing[-1][0]["cumulative_usable_surface_energy"])
        self.assertIsNone(missing[-1][0]["usable_surface_area_time_fraction"])

    def test_full_coverage_reproduces_strict_energy_exactly(self):
        records = sequence([(0.0, 2.0, 1.0), (0.07, 3.0, 1.0), (0.23, 5.0, 1.0)])
        for event in records:
            row = event[0]
            self.assertEqual(
                row["cumulative_usable_surface_energy"],
                row["cumulative_measured_energy"],
            )
            self.assertEqual(
                row["usable_surface_covered_duration"], row["covered_duration"]
            )
            self.assertEqual(
                row["usable_surface_interval_energy"], row["interval_energy"]
            )
        self.assertEqual(records[-1][0]["usable_surface_area_time_fraction"], 1.0)

    def test_combination_keeps_parent_ledgers_and_starts_child_at_zero(self):
        acc = GroupEnergyAccumulator()
        labels = np.repeat([0, 1], 32)
        records = []
        previous = None

        for i in range(2):
            c = plane(time=i * 0.1)
            # Both parent groups have a known half-area contribution.
            c["thermalization_flux_valid"][16:32] = False
            c["thermalization_flux_valid"][48:] = False
            nodes = [node(i, g, g, i > 0) for g in (0, 1)]
            edges = (
                []
                if previous is None
                else [
                    edge("continuation", [a["node_id"]], [b["node_id"]])
                    for a, b in zip(previous, nodes)
                ]
            )
            records.append(acc.push(c, labels, delta(i, i * 0.1, nodes, edges)))
            previous = nodes

        # The merged group starts its own energy history at this event.
        child = node(2, 0, 2)
        c = plane(time=0.2)
        c["thermalization_flux_valid"][32:] = False
        records.append(
            acc.push(
                c,
                np.zeros(64, int),
                delta(
                    2,
                    0.2,
                    [child],
                    [
                        edge(
                            "combination",
                            [n["node_id"] for n in previous],
                            [child["node_id"]],
                        )
                    ],
                ),
            )
        )

        row = records[-1][0]
        np.testing.assert_allclose(
            row["accepted_parent_usable_surface_energies"], [0.05, 0.05]
        )
        self.assertEqual(row["cumulative_usable_surface_energy"], 0.0)
        self.assertEqual(row["usable_surface_covered_duration"], 0.0)
        self.assertEqual(row["segment_observed_duration"], 0.0)
        self.assertFalse(row["usable_surface_interval_valid"])
        self.assertIsNone(row["usable_surface_area_time_fraction"])

        next_node = node(3, 0, 2, True)
        c["time"] = 0.3
        records.append(
            acc.push(
                c,
                np.zeros(64, int),
                delta(
                    3,
                    0.3,
                    [next_node],
                    [edge("continuation", [child["node_id"]], [next_node["node_id"]])],
                ),
            )
        )
        self.assertAlmostEqual(records[-1][0]["cumulative_usable_surface_energy"], 0.1)
        check_group_energy_sequence(records)

    def test_separation_and_distance_specific_links_do_not_transfer_energy(self):
        acc = GroupEnergyAccumulator()
        a = node(0, 0, 0)
        acc.push(plane(), np.zeros(64, int), delta(0, 0.0, [a]))
        b = node(1, 0, 0, True)
        acc.push(
            plane(time=0.1),
            np.zeros(64, int),
            delta(1, 0.1, [b], [edge("continuation", [a["node_id"]], [b["node_id"]])]),
        )

        children = [node(2, 0, 1), node(2, 1, 2)]
        rows = acc.push(
            plane(time=0.2),
            np.repeat([0, 1], 32),
            delta(
                2,
                0.2,
                children,
                [edge("separation", [b["node_id"]], [n["node_id"] for n in children])],
            ),
        )
        for row in rows:
            self.assertEqual(row["cumulative_usable_surface_energy"], 0.0)
            self.assertEqual(row["accepted_parent_usable_surface_energies"], [0.2])
        target = node(3, 0, 3)
        row = acc.push(
            plane(time=0.3),
            np.zeros(64, int),
            delta(
                3,
                0.3,
                [target],
                [
                    edge(
                        "continuation",
                        [children[0]["node_id"]],
                        [target["node_id"]],
                        "distance_specific",
                    )
                ],
            ),
        )[0]

        self.assertEqual(row["cumulative_usable_surface_energy"], 0.0)
        self.assertEqual(row["accepted_parent_usable_surface_energies"], [])

    def test_batch_checker_detects_energy_or_coverage_tampering(self):
        original = sequence([(0.0, 2.0, 0.5), (0.2, 3.0, 0.5)])

        for field in (
            "cumulative_usable_surface_energy",
            "usable_surface_covered_duration",
            "usable_surface_area_time_fraction",
            "usable_surface_time_fraction",
        ):
            changed = copy.deepcopy(original)
            changed[-1][0][field] += 0.1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                check_group_energy_sequence(changed)

    def test_writer_saves_both_diagnostics_and_coverage_in_json_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = GroupEnergyWriter(Path(tmp) / "power")
            previous = None

            for i in range(2):
                n = node(i, 0, 0, i > 0)
                c = plane(time=0.1 * i)
                c["thermalization_flux_valid"][32:] = False
                edges = (
                    []
                    if previous is None
                    else [edge("continuation", [previous], [n["node_id"]])]
                )
                writer.receive(c, np.zeros(64, int), delta(i, 0.1 * i, [n], edges))
                previous = n["node_id"]
            writer.close()

            meta = json.loads((writer.directory / "metadata.json").read_text())
            self.assertEqual(meta["schema_version"], 2)
            self.assertEqual(meta["status"], "complete")

            saved = json.loads((writer.directory / "event_0001.json").read_text())[0]
            with (writer.directory / "history.csv").open() as f:
                rows = list(csv.DictReader(f))

            self.assertEqual(
                float(rows[-1]["cumulative_usable_surface_energy"]),
                saved["cumulative_usable_surface_energy"],
            )
            self.assertEqual(rows[-1]["cumulative_measured_energy"], "")


if __name__ == "__main__":
    unittest.main()
