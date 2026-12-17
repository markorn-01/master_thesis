"""Known integrals, periodic seams, quality gaps and accepted branch ledgers."""

import copy
import unittest

import numpy as np

from experiments.turbulence.periodic_group_energy import (
    PeriodicEnergyAccumulator,
    check_energy_sequence,
)
from experiments.turbulence.periodic_group_power import (
    group_measurements,
    translate_catalog,
)
from experiments.turbulence.review_periodic_energy import (
    energy_links,
    segment_summaries,
)

from tests.experiments.test_group_power import node, delta, edge
from tests.experiments.test_periodic_group_power import periodic_plane, combine


def push(acc, change, catalog=None, labels=None):
    catalog = periodic_plane() if catalog is None else catalog
    labels = np.zeros(len(catalog["positions"]), int) if labels is None else labels
    measured = group_measurements(catalog, labels, change["nodes"])
    for row in measured:
        row.update(event=change["event"], time=change["time"])
    before = copy.deepcopy(measured)
    result = acc.push(measured, change)
    assert measured == before, "Accumulator mutated input power rows."
    return result


def series(values):
    acc = PeriodicEnergyAccumulator()
    sequence = []
    deltas = []
    previous = None
    for event, (time, flux, fraction) in enumerate(values):
        n = node(event, 0, 0, event > 0)
        change = delta(
            event,
            time,
            [n],
            []
            if previous is None
            else [edge("continuation", [previous], [n["node_id"]])],
        )
        c = periodic_plane(flux=flux, x=(7 + event) % 8)
        c["thermalization_flux_valid"][round(64 * fraction) :] = False
        sequence.append(push(acc, change, c))
        deltas.append(change)
        previous = n["node_id"]
    return sequence, deltas


class PeriodicGroupEnergyTests(unittest.TestCase):
    def test_linear_power_integrates_exactly_using_actual_irregular_times(self):
        times = (0.0, 0.07, 0.23)
        sequence, changes = series([(t, 2 + 3 * t, 1.0) for t in times])
        row = sequence[-1][0]
        expected = 2 * times[-1] + 1.5 * times[-1] ** 2

        self.assertAlmostEqual(row["cumulative_usable_surface_energy"], expected)
        self.assertEqual(
            row["cumulative_measured_energy"], row["cumulative_usable_surface_energy"]
        )
        self.assertAlmostEqual(row["usable_surface_covered_duration"], 0.23)
        self.assertEqual(row["usable_surface_area_time_fraction"], 1.0)
        self.assertEqual(row["usable_surface_time_fraction"], 1.0)
        self.assertEqual(sequence[0][0]["cumulative_usable_surface_energy"], 0.0)
        self.assertFalse(sequence[0][0]["usable_surface_interval_valid"])
        self.assertIsNone(sequence[0][0]["usable_surface_time_fraction"])
        report = check_energy_sequence(sequence, changes)

        self.assertEqual(report["checked_strict_intervals"], 2)

    def test_two_layers_straddling_seam_do_not_double_energy_under_translation(self):
        acc = PeriodicEnergyAccumulator()
        records = []
        changes = []
        c = combine(periodic_plane(x=0), periodic_plane(x=7))
        for event, time in enumerate((0.0, 0.1, 0.3)):
            n = node(event, 0, 0, event > 0)
            change = delta(
                event,
                time,
                [n],
                []
                if event == 0
                else [
                    edge(
                        "continuation",
                        [node(event - 1, 0, 0)["node_id"]],
                        [n["node_id"]],
                    )
                ],
            )
            records.append(
                push(acc, change, translate_catalog(c, np.array([event, 0, 0])))
            )
            changes.append(change)

        self.assertAlmostEqual(records[-1][0]["cumulative_usable_surface_energy"], 0.6)
        self.assertEqual(records[-1][0]["unique_patches"], 64)
        self.assertEqual(records[-1][0]["duplicate_projected_samples"], 64)
        check_energy_sequence(records, changes)

    def test_changing_usable_area_integrates_measured_power_without_rescaling(self):
        sequence, changes = series([(0.0, 2.0, 0.25), (0.2, 4.0, 0.75)])
        row = sequence[-1][0]

        self.assertAlmostEqual(row["cumulative_usable_surface_energy"], 0.35)
        self.assertIsNone(row["cumulative_measured_energy"])
        self.assertAlmostEqual(row["usable_surface_area_time_fraction"], 0.5)
        self.assertEqual(row["usable_surface_time_fraction"], 1.0)
        self.assertEqual(row["strict_time_fraction"], 0.0)
        check_energy_sequence(sequence, changes)

    def test_missing_interval_is_not_bridged_but_valid_zero_is_used(self):
        sequence, changes = series(
            [(0.0, 2.0, 0.5), (0.1, 2.0, 0.0), (0.2, 0.0, 0.5), (0.3, 2.0, 1.0)]
        )

        self.assertIsNone(sequence[1][0]["measured_power"])
        self.assertFalse(sequence[2][0]["usable_surface_interval_valid"])
        self.assertEqual(sequence[2][0]["measured_power"], 0.0)
        last = sequence[-1][0]

        self.assertAlmostEqual(last["cumulative_usable_surface_energy"], 0.1)
        self.assertAlmostEqual(last["usable_surface_time_fraction"], 1 / 3)
        self.assertEqual(len(energy_links([r[0] for r in sequence])), 1)
        self.assertEqual(energy_links([r[0] for r in sequence])[0][0], [0.2, 0.3])
        check_energy_sequence(sequence, changes)
        missing, change = series([(0.0, 2.0, 0.0), (0.1, 2.0, 0.0)])

        self.assertIsNone(missing[-1][0]["cumulative_usable_surface_energy"])
        check_energy_sequence(missing, change)

    def test_previously_accumulated_energy_survives_a_gap_without_filling_it(self):
        sequence, changes = series(
            [
                (0.0, 2.0, 1.0),
                (0.1, 2.0, 1.0),
                (0.2, 2.0, 0.0),
                (0.3, 4.0, 1.0),
                (0.5, 4.0, 1.0),
            ]
        )

        self.assertAlmostEqual(sequence[1][0]["cumulative_usable_surface_energy"], 0.2)
        for event in (2, 3):
            self.assertAlmostEqual(
                sequence[event][0]["cumulative_usable_surface_energy"], 0.2
            )
            self.assertFalse(sequence[event][0]["usable_surface_interval_valid"])
        row = sequence[-1][0]

        self.assertAlmostEqual(row["cumulative_usable_surface_energy"], 1.0)
        self.assertAlmostEqual(row["usable_surface_covered_duration"], 0.3)
        self.assertAlmostEqual(row["usable_surface_time_fraction"], 0.6)
        self.assertEqual(len(energy_links([r[0] for r in sequence])), 2)
        check_energy_sequence(sequence, changes)

    def test_absent_group_cannot_reappear_under_its_old_segment_id(self):
        acc = PeriodicEnergyAccumulator()
        a = node(0, 0, 0)
        first = push(acc, delta(0, 0.0, [a]))
        empty_delta = delta(1, 0.1, [])
        middle = push(acc, empty_delta, labels=np.full(64, -1))

        self.assertIsNone(middle[0]["cumulative_usable_surface_energy"])
        with self.assertRaises(ValueError):
            push(acc, delta(2, 0.2, [node(2, 0, 0)]))
        b = node(2, 0, 1)
        final_delta = delta(2, 0.2, [b])
        final = push(acc, final_delta)

        self.assertEqual(final[0]["cumulative_usable_surface_energy"], 0.0)
        check_energy_sequence(
            [first, middle, final], [delta(0, 0.0, [a]), empty_delta, final_delta]
        )

    def test_combination_and_separation_keep_parents_without_transfer(self):
        acc = PeriodicEnergyAccumulator()
        records = []
        changes = []
        labels = np.repeat([0, 1], 32)
        for event in (0, 1):
            nodes = [node(event, group, group, event > 0) for group in (0, 1)]
            change = delta(
                event,
                event * 0.1,
                nodes,
                []
                if event == 0
                else [
                    edge(
                        "continuation",
                        [node(0, g, g)["node_id"]],
                        [node(1, g, g)["node_id"]],
                    )
                    for g in (0, 1)
                ],
            )
            records.append(push(acc, change, labels=labels))
            changes.append(change)
        child = node(2, 0, 2)
        change = delta(
            2,
            0.2,
            [child],
            [
                edge(
                    "combination",
                    [node(1, g, g)["node_id"] for g in (0, 1)],
                    [child["node_id"]],
                )
            ],
        )
        records.append(push(acc, change))
        changes.append(change)
        row = records[-1][0]

        np.testing.assert_allclose(
            row["accepted_parent_usable_surface_energies"], [0.1, 0.1]
        )
        self.assertEqual(row["cumulative_usable_surface_energy"], 0.0)
        self.assertFalse(row["usable_surface_interval_valid"])
        next_node = node(3, 0, 2, True)
        change = delta(
            3,
            0.3,
            [next_node],
            [edge("continuation", [child["node_id"]], [next_node["node_id"]])],
        )
        records.append(push(acc, change))
        changes.append(change)
        children = [node(4, g, g + 3) for g in (0, 1)]
        change = delta(
            4,
            0.4,
            children,
            [
                edge(
                    "separation",
                    [next_node["node_id"]],
                    [n["node_id"] for n in children],
                )
            ],
        )
        records.append(push(acc, change, labels=labels))
        changes.append(change)
        for row in records[-1]:
            self.assertEqual(row["cumulative_usable_surface_energy"], 0.0)
            np.testing.assert_allclose(
                row["accepted_parent_usable_surface_energies"], [0.2]
            )
        report = check_energy_sequence(records, changes)

        self.assertEqual(report["checked_branch_children"], 3)
        ledgers = segment_summaries(records)

        self.assertEqual(len(ledgers), 5)
        self.assertEqual(ledgers[0]["last_event"], 1)
        self.assertAlmostEqual(
            ledgers[0]["accumulated_measured_dissipated_energy"], 0.1
        )
        self.assertAlmostEqual(
            ledgers[2]["accumulated_measured_dissipated_energy"], 0.2
        )

    def test_conditional_links_and_ungrouped_rows_have_no_carried_energy(self):
        acc = PeriodicEnergyAccumulator()
        a = node(0, 0, 0)
        first = push(acc, delta(0, 0.0, [a]))
        b = node(1, 0, 1)
        change = delta(
            1,
            0.1,
            [b],
            [edge("continuation", [a["node_id"]], [b["node_id"]], "distance_specific")],
        )
        second = push(acc, change, labels=np.repeat([0, -1], 32))

        self.assertEqual(second[0]["cumulative_usable_surface_energy"], 0.0)
        self.assertEqual(second[0]["accepted_parent_segments"], [])
        self.assertIsNone(second[1]["cumulative_usable_surface_energy"])
        self.assertIsNotNone(second[1]["measured_power"])
        check_energy_sequence([first, second], [delta(0, 0.0, [a]), change])

    def test_unresolved_cyclic_geometry_does_not_invent_zero_energy(self):
        c = combine(periodic_plane(n=4, x=0), periodic_plane(n=4, x=1))
        c = combine(c, combine(periodic_plane(n=4, x=2), periodic_plane(n=4, x=3)))
        acc = PeriodicEnergyAccumulator()
        for event, time in enumerate((0.0, 0.1)):
            n = node(event, 0, 0, bool(event))
            change = delta(
                event,
                time,
                [n],
                []
                if event == 0
                else [edge("continuation", [node(0, 0, 0)["node_id"]], [n["node_id"]])],
            )
            row = push(acc, change, c)[0]
            self.assertIsNone(row["measured_power"])
            self.assertIsNone(row["cumulative_usable_surface_energy"])
            self.assertFalse(row["usable_surface_interval_valid"])

    def test_bad_shared_graph_reused_ids_and_nonadjacent_schedule_are_rejected(self):
        acc = PeriodicEnergyAccumulator()
        a = node(0, 0, 0)
        push(acc, delta(0, 0.0, [a]))
        for change in (
            delta(2, 0.1, [node(2, 0, 1)]),
            delta(1, 0.0, [node(1, 0, 1)]),
            delta(1, 0.1, [node(1, 0, 0)]),
            delta(1, 0.1, [node(1, 0, 0, True)]),
        ):
            with self.assertRaises(ValueError):
                push(acc, change)
        b = node(1, 0, 0, True)
        bad = edge("continuation", [a["node_id"]], [b["node_id"]])
        with self.assertRaises(ValueError):
            push(acc, delta(1, 0.1, [b], [bad, bad]))
        row = push(acc, delta(1, 0.1, [b], [bad]))[0]

        self.assertAlmostEqual(row["cumulative_usable_surface_energy"], 0.2)

    def test_batch_check_detects_tampered_integral_coverage_or_parent_ledger(self):
        sequence, changes = series([(0.0, 2.0, 0.5), (0.1, 4.0, 0.75)])
        for key in (
            "cumulative_usable_surface_energy",
            "usable_surface_area_time_fraction",
            "usable_surface_time_fraction",
        ):
            bad = copy.deepcopy(sequence)
            bad[-1][0][key] += 0.2
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check_energy_sequence(bad, changes)
        bad = copy.deepcopy(sequence)
        bad[-1][0]["accepted_parent_usable_surface_energies"] = [4.0]
        with self.assertRaises(AssertionError):
            check_energy_sequence(bad, changes)


if __name__ == "__main__":
    unittest.main()
