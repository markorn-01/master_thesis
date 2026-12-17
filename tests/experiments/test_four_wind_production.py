"""Production preparation keeps budget, provenance and memory scopes explicit."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.turbulence.benchmark_four_wind import (
    argument_parser,
    worker_command,
    tracking_memory_summary,
)
from experiments.turbulence.four_wind_setup import (
    check_baseline,
    build_problem,
    HOST_REDUCTIONS,
)
from experiments.turbulence.run_four_wind_pilot import argument_parser as pilot_parser


class FourWindProductionTests(unittest.TestCase):
    def test_isolated_worker_receives_budget_reference_and_memory_mode(self):
        args = argument_parser().parse_args(
            [
                "--num-cells",
                "256",
                "--match-source-budget",
                "accepted/metadata.json",
                "--memory-check",
                "--require-gpu",
                "--output-dir",
                "memory",
            ]
        )
        command = worker_command(args, "tracked", Path("memory/tracked"))

        self.assertIn("--memory-check", command)
        self.assertIn("--require-gpu", command)
        self.assertEqual(command[command.index("--num-cells") + 1], "256")
        self.assertEqual(
            command[command.index("--match-source-budget") + 1],
            str(Path("accepted/metadata.json").resolve()),
        )

    def test_large_grid_is_allowed_without_allocating_it_but_retained_states_are_not(
        self,
    ):
        args = pilot_parser().parse_args(["--num-cells", "256"])
        # Stop just before allocation: this tests the application guard, not a
        # claim that a 256-cubed simulation was run on the test machine.
        with patch(
            "experiments.turbulence.four_wind_setup.turbulence_problem",
            side_effect=RuntimeError("before_allocation"),
        ):
            with self.assertRaisesRegex(RuntimeError, "before_allocation"):
                build_problem(args)
        from experiments.turbulence.run_hydro_pilot import validate_args

        validate_args(args)
        args.verify_offline = True
        with self.assertRaisesRegex(ValueError, "limited to 64"):
            validate_args(args)

    def test_performance_version_allows_only_pinned_changes_and_keeps_old_manifest(
        self,
    ):
        original = HOST_REDUCTIONS.read_bytes()

        self.assertEqual(check_baseline(), "27763732624fdd84fbae9a728f03a615ed03cadb")
        source = json.loads(original)
        for damage in ("extra_source", "wrong_ancestor", "wrong_current"):
            changed = copy.deepcopy(source)
            name = next(iter(changed["sources"]))
            if damage == "extra_source":
                changed["sources"]["unexpected.py"] = changed["sources"][name]
            else:
                field = (
                    "previous_sha256"
                    if damage == "wrong_ancestor"
                    else "optimized_sha256"
                )
                changed["sources"][name][field] = "0" * 64
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "version.json"
                path.write_text(json.dumps(changed))
                with patch(
                    "experiments.turbulence.four_wind_setup.HOST_REDUCTIONS", path
                ):
                    with self.assertRaises(ValueError):
                        check_baseline()

        self.assertEqual(HOST_REDUCTIONS.read_bytes(), original)

    def test_memory_summary_keeps_catalog_bytes_separate_from_process_peak(self):
        rows = [
            dict(
                accounting=dict(detected_samples=n),
                footprint=dict(max_processing_geometry_bytes=b),
            )
            for n, b in ((0, 0), (100, 4000), (70, 6000))
        ]
        with patch(
            "experiments.turbulence.tracking_products.load_delta", side_effect=rows
        ):
            summary = tracking_memory_summary(Path("tracking"), 3)

        self.assertEqual(summary["maximum_surface_samples"], 100)
        self.assertEqual(summary["maximum_retained_processing_geometry_bytes"], 6000)
        self.assertIn("excludes KD trees", summary["scope"])

    def test_failed_probe_preserves_a_readable_root_report(self):
        from experiments.turbulence.benchmark_four_wind import main

        def fail(args, mode):
            directory = args.output_dir / mode
            directory.mkdir()
            (directory / "failure.json").write_text(
                json.dumps(
                    dict(
                        status="failed",
                        returncode=1,
                        sampled_peak_gpu_process_mib=10000,
                        worker_log=str(directory / "worker.log"),
                    )
                )
            )
            raise RuntimeError("worker ran out of memory")

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "probe"
            argv = [
                "benchmark_four_wind",
                "--memory-check",
                "--output-dir",
                str(output),
            ]
            with (
                patch("sys.argv", argv),
                patch("experiments.turbulence.benchmark_four_wind.launch", fail),
            ):
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    main()
            report = json.loads((output / "memory_check.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["sampled_peak_gpu_process_mib"], 10000)
            self.assertTrue(report["memory_probe_only"])


if __name__ == "__main__":
    unittest.main()
