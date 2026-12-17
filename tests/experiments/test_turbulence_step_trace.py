"""Trace diagnostics must distinguish schedule, driving and gas differences."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import numpy as np

from astronomix import time_integration
from astronomix.time_stepping._utils import _unpad
from experiments.turbulence.run_hydro_pilot import (
    argument_parser,
    build_problem,
    validate_args,
)
from experiments.turbulence.step_trace import (
    StepTrace,
    compare_step_traces,
    finish_trace,
)


class TurbulenceStepTraceTests(unittest.TestCase):
    def write_step(
        self, trace, phase_offset=0.0, hydro_offset=0.0, kick_offset=0.0, dt=0.005
    ):
        a = np.ones((5, 8, 8, 8), np.float32)
        hydro = a.copy()
        hydro[4, 1, 2, 3] += hydro_offset
        driven = hydro.copy()
        driven[1, 2, 3, 4] += kick_offset
        trace.receive(
            np.float32(0),
            np.float32(dt),
            np.float32(dt),
            np.int32(0),
            np.ones((2, 3, 2), np.float32) + phase_offset,
            np.array([1, 2], np.uint32),
            np.ones(3),
            hydro,
            driven,
        )

    def test_driving_and_hydro_errors_are_reported_separately(self):
        with TemporaryDirectory() as folder:
            trace = StepTrace(folder)
            trace.begin("online")
            self.write_step(trace, phase_offset=0.01, hydro_offset=0.01)
            trace.begin("offline_reference")
            self.write_step(trace)
            trace.begin("stored_repeat")
            self.write_step(trace)
            result = finish_trace(folder, trace, (1, 1))
            report = result["independent_workflows"]
            self.assertTrue(report["schedule_exact"])
            self.assertTrue(report["patterns_exact"])
            self.assertFalse(report["driving_state_passed"])
            self.assertFalse(report["post_hydro_passed"])
            self.assertEqual(
                report["first_differences"]["post_hydro_first_strict_failure"]["step"],
                0,
            )
            self.assertTrue(result["stored_repeat"]["post_kick_exact"])
            self.assertTrue(result["stored_trace_counts_match_iterations"])
            self.assertTrue((Path(folder) / "step_trace/manifest.json").exists())

    def test_timestep_and_kick_changes_cannot_look_like_hydro_changes(self):
        with TemporaryDirectory() as folder:
            trace = StepTrace(folder)
            trace.begin("online")
            self.write_step(trace, kick_offset=0.01, dt=0.006)
            trace.begin("offline_reference")
            self.write_step(trace)
            result = compare_step_traces(folder)
            self.assertFalse(result["schedule_passed"])
            self.assertTrue(result["driving_state_exact"])
            self.assertTrue(result["post_hydro_exact"])
            self.assertFalse(result["post_kick_passed"])
            self.assertEqual(
                result["first_differences"]["post_kick_first_nonexact"]["step"], 0
            )

    def test_missing_steps_and_unguarded_trace_cannot_pass(self):
        with TemporaryDirectory() as folder:
            trace = StepTrace(folder)
            trace.begin("online")
            self.write_step(trace)
            trace.begin("offline_reference")
            self.assertFalse(compare_step_traces(folder)["comparison_complete"])
        with self.assertRaises(ValueError):
            validate_args(argument_parser().parse_args(["--trace-evolution"]))

    def test_real_observer_sees_hydro_then_driving_and_the_returned_final_state(self):
        args = argument_parser().parse_args(
            ["--num-cells", "8", "--num-analysis", "3", "--t-end", ".01"]
        )
        initial, config, params, rv = build_problem(args)
        rows = []

        def receive(time, dt, hydro, driven):
            rows.append(
                (
                    float(time),
                    float(dt),
                    np.asarray(hydro).copy(),
                    np.asarray(driven).copy(),
                )
            )

        def observer(time, dt, driving, hydro, driven):
            jax.debug.callback(
                receive,
                time,
                dt,
                _unpad(hydro, config),
                _unpad(driven, config),
                ordered=True,
            )

        observed = time_integration(initial, config, params, rv, step_observer=observer)
        jax.block_until_ready(observed)
        jax.effects_barrier()
        self.assertEqual(len(rows), int(observed.num_iterations))
        np.testing.assert_array_equal(rows[-1][3], observed.final_state)
        # First hydro update of a uniform, motionless gas is unchanged; the
        # driver then changes velocity but not density or pressure.
        np.testing.assert_allclose(rows[0][2], initial, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(
            rows[0][2][[rv.density_index, rv.pressure_index]],
            rows[0][3][[rv.density_index, rv.pressure_index]],
        )
        self.assertGreater(np.max(np.abs(rows[0][3][1:4] - rows[0][2][1:4])), 0)
        plain = time_integration(initial, config, params, rv)

        np.testing.assert_allclose(
            observed.final_state, plain.final_state, rtol=1e-6, atol=1e-8
        )
        self.assertEqual(int(observed.num_iterations), int(plain.num_iterations))


if __name__ == "__main__":
    unittest.main()
