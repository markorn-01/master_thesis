"""Continuation must preserve physics, stochastic carry and one executable."""

import unittest

import jax.numpy as jnp
import numpy as np
from jax.experimental import enable_x64

from astronomix import time_integration
from experiments.turbulence.run_hydro_pilot import argument_parser, build_problem
from experiments.turbulence.separate_evolution import (
    HydroAdvance,
    evolve_events,
    compare_driving_histories,
)


class SeparateTurbulenceEvolutionTests(unittest.TestCase):
    def problem(self):
        args = argument_parser().parse_args(["--num-cells", "8"])
        return build_problem(args)

    def test_analysis_between_intervals_reuses_one_executable_and_preserves_states(
        self,
    ):
        state, config, params, rv = self.problem()
        engine = HydroAdvance(state, config, params, rv)
        compiled = engine.compiled
        measurements = []

        def analyze(time, physical):
            measurements.append((time, float(jnp.mean(physical[4] ** 2))))

        online = evolve_events(
            engine, params.snapshot_timepoints, consume=analyze, retain_states=True
        )
        offline = evolve_events(engine, params.snapshot_timepoints, retain_states=True)

        self.assertIs(engine.compiled, compiled)
        self.assertEqual(engine.call_count, 8)
        self.assertEqual(len(measurements), 5)
        self.assertEqual(online.segment_iterations, offline.segment_iterations)
        for a, b in zip(online.states, offline.states):
            np.testing.assert_array_equal(a, b)

        self.assertTrue(compare_driving_histories(online, offline)["exact"])

    def test_continuation_matches_existing_solver_before_the_first_pattern_change(self):
        # A controlled compatibility check away from OU switch boundaries.
        # Whole-program clock rounding near a switch is a separate limitation;
        # do not claim identical full stochastic histories to the old API.
        with enable_x64():
            args = argument_parser().parse_args(["--num-cells", "8", "--t-end", ".02"])
            state, config, params, rv = build_problem(args)
            engine = HydroAdvance(state, config, params, rv)
            result = evolve_events(
                engine, params.snapshot_timepoints, retain_states=True
            )
            reference = time_integration(state, config, params, rv)
            np.testing.assert_allclose(
                result.time_points, reference.time_points, rtol=0, atol=1e-6
            )
            for a, b in zip(result.states, reference.states):
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)
            self.assertEqual(result.num_iterations, int(reference.num_iterations))
            self.assertEqual(int(result.final_carry.driving_state.step), 0)

    def test_reseeding_between_intervals_is_detectably_wrong(self):
        state, config, params, rv = self.problem()
        engine = HydroAdvance(state, config, params, rv)
        time, carry, _ = engine.advance(engine.initial, 0.0, 0.025)
        _, correct, _ = engine.advance(carry, time, 0.05)
        reseeded = engine.initial._replace(primitive_state=carry.primitive_state)
        _, wrong, _ = engine.advance(reseeded, time, 0.05)

        self.assertFalse(
            np.allclose(correct.driving_state.ou_phases, wrong.driving_state.ou_phases)
        )
        self.assertFalse(
            np.allclose(
                engine.physical(correct), engine.physical(wrong), rtol=1e-6, atol=1e-8
            )
        )

    def test_zero_driving_preserves_the_uniform_physical_control(self):
        state, config, params, rv = self.problem()
        params = params._replace(
            turbulence_driving_params=params.turbulence_driving_params._replace(
                amplitude_factor=0.0
            )
        )
        result = evolve_events(
            HydroAdvance(state, config, params, rv),
            params.snapshot_timepoints,
            retain_states=True,
        )
        for physical in result.states:
            np.testing.assert_allclose(physical, state, rtol=1e-6, atol=1e-8)

        self.assertGreater(int(result.final_carry.driving_state.step), 0)

    def test_invalid_times_and_unsupported_boundary_candidate_are_rejected(self):
        state, config, params, rv = self.problem()
        engine = HydroAdvance(state, config, params, rv)
        for times in (
            [0.01, 0.1],
            [0.0, 0.05, 0.05, 0.1],
            [0.0, np.nan, 0.1],
            [0.0, 0.05, 0.11],
        ):
            with self.subTest(times=times), self.assertRaises(ValueError):
                evolve_events(engine, times)
        with self.assertRaises(ValueError):
            HydroAdvance(
                state, config._replace(turbulence_driving_barrier=True), params, rv
            )


if __name__ == "__main__":
    unittest.main()
