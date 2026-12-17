"""Full-state checks must expose state errors separately from analyzer errors."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.turbulence.verification import (
    state_difference,
    state_sequence,
    diagnose,
    full_verification,
)
from experiments.turbulence.run_hydro_pilot import argument_parser, validate_args


FIELDS = ["density", "velocity_x", "velocity_y", "velocity_z", "pressure"]


class TurbulenceVerificationTests(unittest.TestCase):
    def test_full_state_comparison_detects_an_error_outside_saved_slice(self):
        a = np.ones((5, 8, 8, 8), np.float32)
        b = a.copy()
        b[4, 1, 1, 1] += 0.001
        result = state_difference(a, b, FIELDS)

        self.assertFalse(result["passed"])
        self.assertTrue(result["fields"]["density"]["passed"])
        self.assertFalse(result["fields"]["pressure"]["passed"])
        self.assertNotEqual(result["actual_sha256"], result["reference_sha256"])

    def test_exact_states_and_matching_clock_pass(self):
        a = np.ones((5, 8, 8, 8), np.float32)
        result = state_sequence([a, a], [a, a], [0.0, 0.1], [0.0, 0.1], FIELDS)

        self.assertTrue(result["passed"])
        self.assertTrue(result["exact"])

    def test_matching_nonfinite_gas_cannot_pass(self):
        a = np.ones((5, 8, 8, 8), np.float32)
        a[4, 0, 0, 0] = np.nan

        self.assertFalse(state_difference(a, a, FIELDS)["passed"])

    def test_mismatching_shapes_or_clock_cannot_pass(self):
        a = np.ones((5, 8, 8, 8), np.float32)

        self.assertFalse(state_difference(a, a[:4], FIELDS)["passed"])
        self.assertFalse(
            state_sequence([a], [a, a], [0.0], [0.0, 0.1], FIELDS)["passed"]
        )
        self.assertFalse(state_sequence([a], [a], [0.0], [0.1], FIELDS)["passed"])

    def test_diagnosis_separates_state_changes_from_same_input_analysis(self):
        good = dict(summary=dict(saved_products_pass_strict_policy=True), exact=True)
        bad = dict(summary=dict(saved_products_pass_strict_policy=False), exact=True)
        repeated = dict(exact=True)
        a = diagnose(dict(passed=False), good, repeated, repeated)

        self.assertEqual(
            a, ["online_and_stored_evolving_states_exceed_strict_tolerance"]
        )
        b = diagnose(dict(passed=True), bad, repeated, repeated)

        self.assertEqual(
            b,
            [
                "in_loop_and_standalone_analysis_of_identical_states_exceed_strict_tolerance"
            ],
        )
        c = diagnose(dict(passed=True), good, dict(exact=False), repeated)

        self.assertIn("stored_solver_not_bitwise_repeatable", c)

    def test_capture_is_explicit_and_small(self):
        parser = argument_parser()
        for flags in (
            ["--audit-verification"],
            ["--verify-offline", "--audit-verification", "--num-cells", "64"],
            ["--verify-offline", "--audit-verification", "--num-analysis", "10"],
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                validate_args(parser.parse_args(flags))
        validate_args(parser.parse_args(["--verify-offline", "--audit-verification"]))

    def test_failed_state_and_analyzer_checks_are_both_written(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            times = [0.0, 0.1]
            (root / "metadata.json").write_text(json.dumps(dict(requested_times=times)))
            for side in (
                "online",
                "offline_reference",
                "same_state_reference",
                "same_state_repeat",
            ):
                path = root / side
                path.mkdir()
                for i, time in enumerate(times):
                    for prefix in ("surfaces", "histograms", "slice"):
                        value = (
                            3.0
                            if prefix == "surfaces"
                            and i == 1
                            and side.startswith("same_state")
                            else 2.0
                        )
                        np.savez(
                            path / f"{prefix}_{i:04d}.npz",
                            value=np.array([value]),
                            time=np.asarray(time),
                        )
                for table in ("history.csv", "flow_history.csv"):
                    with (path / table).open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=["time", "value"])
                        writer.writeheader()
                        for time in times:
                            writer.writerow(dict(time=time, value=2.0))
            a = [np.ones((5, 4, 4, 4), np.float32) for _ in times]
            b = [x.copy() for x in a]
            b[0][4, 0, 0, 0] += 0.001
            online = SimpleNamespace(states=a, flow=[dict(time=t) for t in times])
            offline = SimpleNamespace(states=b, flow=[dict(time=t) for t in times])
            hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in a]
            replay = SimpleNamespace(input_hashes=hashes)
            stored = SimpleNamespace(
                states=np.asarray(b),
                time_points=np.asarray(times),
                final_state=b[-1],
                num_iterations=4,
            )
            result = full_verification(
                root, online, offline, replay, replay, stored, stored, a[-1], FIELDS
            )
            self.assertFalse(result["passed"])
            self.assertFalse(result["evolving_states_match"])
            self.assertFalse(result["identical_input_analysis_matches"])
            self.assertTrue(
                result["final_gas_state_matches"]
            )  # an earlier mismatch must still fail
            self.assertTrue(result["repeated_stored_solver_exact"])
            report = json.loads((root / "verification_detailed.json").read_text())
            self.assertIn("independent_workflows", report["product_comparisons"])
            self.assertIn("identical_online_states", report["product_comparisons"])
            self.assertEqual(len(result["findings"]), 2)


if __name__ == "__main__":
    unittest.main()
