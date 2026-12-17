import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from argparse import Namespace

import numpy as np

from experiments.wind_bubble.run_collision_front_motion import (
    REFERENCE,
    STAGES,
    StripWriter,
    experiment_plan,
    strip_indices,
)
from experiments.wind_bubble.review_collision_front_motion import (
    persistent_runs,
    production_comparison,
    mark_outer_positive_controls,
)


class CollisionMotionRunnerTests(unittest.TestCase):
    def test_original_source_budgets_are_preserved_at_supported_grids(self):
        for n in (32, 64, 128, 256):
            reference, budget, times, _ = experiment_plan(REFERENCE, n, 321, 0.16)

            self.assertEqual(times.shape, (321,))
            np.testing.assert_allclose(
                budget["discrete_energy_rates"],
                reference["discrete_energy_rates"],
                rtol=1.0e-12,
            )
            np.testing.assert_allclose(
                budget["discrete_mass_rates"],
                reference["discrete_mass_rates"],
                rtol=1.0e-12,
            )

            self.assertEqual(times[160], np.float32(0.08))
            self.assertEqual(times[240], np.float32(0.12))

            for target in (0.375, 0.5):
                coords = (strip_indices(n, target) + 0.5) / n
                self.assertLess(coords[0], target - 1 / n)
                self.assertGreater(coords[-1], target + 1 / n)

    def test_writer_checks_order_shape_and_domain_validity(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = StripWriter(Path(tmp) / "strips", [0.0, 0.01], 16)
            state = np.ones((5, 16, 4, 4), dtype=np.float32)
            stages = np.zeros((len(STAGES), 16, 4, 4), dtype=np.uint8)

            writer.receive(0.0, state, stages, True)
            self.assertEqual(len(writer.hashes), 1)

            with self.assertRaises(ValueError):
                writer.receive(0.0, state, stages, True)
            with self.assertRaises(ValueError):
                writer.receive(0.01, state, stages, False)

            writer.receive(0.01, state, stages, True)
            self.assertEqual(len(writer.actual), 2)

    def test_flow_only_writer_omits_masks_instead_of_saving_false_detections(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = StripWriter(Path(tmp) / "strips", [0.0], 16, stage_names=())
            state = np.ones((5, 16, 4, 4), dtype=np.float32)
            writer.receive(0.0, state, np.empty((0, 16, 4, 4), dtype=np.uint8), True)

            with np.load(writer.directory / "strip_0000.npz") as data:
                self.assertNotIn("production_stages", data.files)
                np.testing.assert_array_equal(data["primitive"], state)

    def test_missing_masks_are_unknown_not_production_misses(self):
        rows = [
            dict(
                event=0,
                x=0.48,
                compatible_10pct=True,
                compatible_above_detection_threshold_10pct=True,
            )
        ]

        production_comparison(rows, None, None, None, None, ())
        self.assertFalse(rows[0]["production_masks_available"])
        self.assertIsNone(rows[0]["production_shock_surface_nearby"])
        self.assertIsNone(rows[0]["above_threshold_without_nearby_surface_10pct"])

    def test_persistence_requires_consecutive_events_and_cannot_bridge_a_gap(self):
        rows = [
            dict(
                track=1,
                region="central_left",
                event=i,
                time=0.06 + 0.001 * i,
                accepted=True,
            )
            for i in (0, 1, 2, 4, 5, 6)
        ]
        self.assertEqual(persistent_runs(rows, "accepted"), [])

        # Extend the second run while keeping the gap at event 3.
        rows += [
            dict(
                track=1,
                region="central_left",
                event=i,
                time=0.06 + 0.001 * i,
                accepted=True,
            )
            for i in (7, 8)
        ]
        self.assertEqual(len(persistent_runs(rows, "accepted")), 1)

    def test_inner_passing_features_cannot_replace_outer_positive_controls(self):
        rows = []
        for event in range(9):
            for track, position, nx, accepted in (
                (0, 0.16, 1.0, False),
                (1, 0.295, -1.0, True),
                (2, 0.84, -1.0, False),
                (3, 0.705, 1.0, True),
            ):
                rows.append(
                    dict(
                        track=track,
                        event=event,
                        time=0.128 + 0.0005 * event,
                        region="outer_control",
                        x=position,
                        normal_x=nx,
                        compatible_10pct=accepted,
                    )
                )

        mark_outer_positive_controls(rows)
        self.assertEqual(len(persistent_runs(rows, "compatible_10pct")), 2)
        self.assertEqual(persistent_runs(rows, "outer_control_compatible_10pct"), [])
        self.assertFalse(any(r["both_outer_controls_pass_at_event"] for r in rows))

    def test_outer_controls_are_matched_in_time_and_require_outward_front_geometry(
        self,
    ):
        rows = [
            dict(
                track=0,
                event=0,
                time=0.0,
                region="outer_control",
                x=0.16,
                normal_x=1.0,
                compatible_10pct=True,
            ),
            dict(
                track=1,
                event=0,
                time=0.0,
                region="outer_control",
                x=0.84,
                normal_x=-1.0,
                compatible_10pct=True,
            ),
            dict(
                track=0,
                event=1,
                time=0.01,
                region="outer_control",
                x=0.15,
                normal_x=-1.0,
                compatible_10pct=True,
            ),
        ]

        mark_outer_positive_controls(rows)
        self.assertTrue(all(r["both_outer_controls_pass_at_event"] for r in rows[:2]))
        self.assertFalse(rows[2]["outer_control_compatible_10pct"])
        self.assertFalse(rows[2]["both_outer_controls_pass_at_event"])

    def test_same_orientation_inner_feature_cannot_replace_unavailable_outermost_fit(
        self,
    ):
        rows = [
            dict(
                track=0, event=0, region="outer_control", x=0.16, compatible_10pct=False
            ),
            dict(
                track=1,
                event=0,
                region="outer_control",
                x=0.25,
                normal_x=1.0,
                compatible_10pct=True,
            ),
        ]

        mark_outer_positive_controls(rows)
        self.assertFalse(any(r["outer_control_compatible_10pct"] for r in rows))

    def test_tied_outermost_features_do_not_create_an_arbitrary_control(self):
        rows = [
            dict(
                track=i,
                event=0,
                region="outer_control",
                x=0.16,
                normal_x=1.0,
                compatible_10pct=True,
            )
            for i in (0, 1)
        ]

        mark_outer_positive_controls(rows)
        self.assertFalse(any(r["outer_control_compatible_10pct"] for r in rows))

    def test_production_support_uses_the_requested_event_and_3d_distance(self):
        n = 32
        x = (np.arange(n) + 0.5) / n
        y, z = (strip_indices(n, target) + 0.5 for target in (0.375, 0.5))
        y, z = y / n, z / n

        # Only the second event has a detected surface at this location.
        masks = np.zeros((2, len(STAGES), n, 4, 4), bool)
        masks[1, STAGES.index("shock_surface"), 15, 1, 1] = True
        rows = [dict(event=i, x=x[15], compatible_10pct=True) for i in (0, 1)]

        production_comparison(rows, masks, x, y, z, STAGES)
        self.assertTrue(rows[0]["compatible_without_nearby_surface_10pct"])
        self.assertFalse(rows[1]["compatible_without_nearby_surface_10pct"])

    def test_analyze_only_refuses_partial_integration(self):
        from experiments.wind_bubble.review_collision_front_motion import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(json.dumps(dict(status="running")))

            with self.assertRaisesRegex(ValueError, "completed strip simulation"):
                run(root)

    def test_analyze_only_does_not_reintegrate_or_allocate_a_new_problem(self):
        from experiments.wind_bubble.run_collision_front_motion import run

        root = Path("saved-simulation")
        output = Path("fresh-review")

        with (
            patch(
                "experiments.wind_bubble.review_collision_front_motion.run",
                return_value={"reviewed": True},
            ) as review,
            patch(
                "experiments.wind_bubble.run_collision_front_motion.time_integration"
            ) as integrate,
            patch(
                "experiments.wind_bubble.run_collision_front_motion.build_problem"
            ) as build,
        ):
            result = run(
                Namespace(analyze_only=True, output_dir=root, analysis_dir=output)
            )

        review.assert_called_once_with(root, output)
        integrate.assert_not_called()
        build.assert_not_called()
        self.assertTrue(result["reviewed"])

    def test_flow_only_preserves_evolved_gas_and_never_computes_stage_masks(self):
        import jax
        from experiments.wind_bubble import run_collision_front_motion as runner

        integrate = runner.time_integration
        final_states = []

        def capture(*args, **kwargs):
            result = integrate(*args, **kwargs)
            jax.block_until_ready(result)
            jax.effects_barrier()
            final_states.append(np.asarray(result))
            return result

        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / "with_masks", Path(tmp) / "flow_only"]
            for flow_only, root in zip((False, True), roots):
                args = Namespace(
                    analyze_only=False,
                    output_dir=root,
                    analysis_dir=None,
                    require_gpu=False,
                    num_cells=32,
                    num_events=9,
                    t_end=0.02,
                    reference_metadata=REFERENCE,
                    flow_only=flow_only,
                )

                # Fail immediately if the flow-only path evaluates the detector stages.
                stage_effect = (
                    AssertionError("Flow-only run called stage_fields")
                    if flow_only
                    else None
                )
                stage_options = (
                    dict(side_effect=stage_effect)
                    if flow_only
                    else dict(wraps=runner.stage_fields)
                )

                with (
                    patch.object(runner, "time_integration", side_effect=capture),
                    patch.object(runner, "stage_fields", **stage_options) as stage,
                ):
                    # Run the full strip analysis while skipping figure generation.
                    with patch(
                        "experiments.wind_bubble.review_collision_front_motion.make_figure"
                    ):
                        report = runner.run(args)

                self.assertEqual(stage.call_count == 0, flow_only)
                self.assertEqual(
                    report["production_comparison_performed"], not flow_only
                )
                if flow_only:
                    self.assertIsNone(
                        report[
                            "persistent_late_central_fronts_without_nearby_production_surface"
                        ]
                    )
                self.assertEqual(
                    json.loads((root / "metadata.json").read_text())["status"],
                    "complete",
                )

            # Compare the final gas state and every saved strip across both modes.
            np.testing.assert_array_equal(final_states[0], final_states[1])
            for name in sorted((roots[0] / "strips").glob("*.npz")):
                with (
                    np.load(name) as full,
                    np.load(roots[1] / "strips" / name.name) as flow,
                ):
                    np.testing.assert_array_equal(full["time"], flow["time"])
                    np.testing.assert_array_equal(full["primitive"], flow["primitive"])
                    self.assertIn("production_stages", full.files)
                    self.assertNotIn("production_stages", flow.files)


if __name__ == "__main__":
    unittest.main()
