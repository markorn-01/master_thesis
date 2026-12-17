"""Causal display, source activation and exact energy-to-group joins."""

import unittest

import numpy as np

from experiments.wind_bubble.animate_group_energy import (
    source_activity,
    visible_rows,
    combination_text,
    percent,
    join_energy,
    energy_palette,
)


class GroupEnergyAnimationTests(unittest.TestCase):
    def test_segment_colors_are_unique_and_reserve_gray_for_ungrouped(self):
        colors = energy_palette(17)

        self.assertEqual(len(set(map(tuple, colors))), 17)
        self.assertTrue(all(max(c) - min(c) > 0.08 for c in colors))
        with self.assertRaises(ValueError):
            energy_palette(29)

    def test_activation_uses_the_solver_precision_at_rounded_event_times(self):
        times = (0.0, 0.02, 0.04, 0.06)

        np.testing.assert_array_equal(
            source_activity(float(np.float32(0.02)), times), [True, True, False, False]
        )
        np.testing.assert_array_equal(
            source_activity(0.019, times), [True, False, False, False]
        )

    def test_future_measurements_and_ungrouped_rows_are_not_history_lines(self):
        rows = [
            dict(event=0, segment_id=0),
            dict(event=1, segment_id=0),
            dict(event=1, segment_id=None),
            dict(event=2, segment_id=1),
        ]

        self.assertEqual(visible_rows(rows, 1), rows[:2])

    def test_combination_is_hidden_until_available_and_ignores_other_gates(self):
        nodes = {
            "a": dict(segment_id=0, time=0.1),
            "b": dict(segment_id=1, time=0.1),
            "c": dict(segment_id=2, time=0.11),
        }
        events = [
            dict(
                event_id="h0",
                available_event=11,
                status="shared",
                kind="combination",
                parents=["a", "b"],
                children=["c"],
            )
        ]

        self.assertIn("No accepted", combination_text(events, nodes, 10))
        self.assertIn("G00+G01 → G02", combination_text(events, nodes, 11))
        events[0]["status"] = "distance_specific"

        self.assertIn("No accepted", combination_text(events, nodes, 11))

    def test_nearly_complete_area_is_not_printed_as_complete(self):
        self.assertEqual(percent(0.99999), ">99.99")
        self.assertEqual(percent(1.0), "100.00")
        self.assertEqual(percent(None), "—")

    def fixture(self):
        c = dict(positions=np.zeros((3, 3)))
        labels = np.array([0, 0, -1])
        nodes = [dict(group=0, segment_id=5, node_id="e0001:g0")]
        rows = [
            dict(
                event=1,
                time=0.1,
                group=0,
                node_id="e0001:g0",
                segment_id=5,
                surface_samples=2,
                cumulative_usable_surface_energy=0.0,
            ),
            dict(
                event=1,
                time=0.1,
                group=-1,
                node_id=None,
                segment_id=None,
                surface_samples=1,
            ),
        ]
        return c, labels, nodes, rows

    def test_join_preserves_group_and_energy_ids_and_accounts_for_ungrouped(self):
        args = self.fixture()
        rows = join_energy(*args, 1, 0.1)

        self.assertEqual(rows, args[-1][:1])
        self.assertEqual(rows[0]["segment_id"], 5)

    def test_join_rejects_changed_clock_id_population_or_missing_schema(self):
        for key, value in (
            ("time", 0.2),
            ("segment_id", 6),
            ("surface_samples", 3),
            ("node_id", "wrong"),
        ):
            c, labels, nodes, rows = self.fixture()
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                join_energy(c, labels, nodes, rows, 1, 0.1)
        c, labels, nodes, rows = self.fixture()
        rows[0].pop("cumulative_usable_surface_energy")
        with self.assertRaisesRegex(ValueError, "Schema-2"):
            join_energy(c, labels, nodes, rows, 1, 0.1)


if __name__ == "__main__":
    unittest.main()
