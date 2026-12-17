"""Activation gates, exact source boundaries and prescribed budget checks."""

import argparse
import importlib
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from astronomix import time_integration
from astronomix._modules._stellar_wind.activation import limit_wind_timestep
from astronomix._modules._stellar_wind.stellar_wind import _wind_injection
from astronomix.option_classes.simulation_config import finalize_config
from experiments.wind_bubble.four_bubble_setup import (
    SOURCES,
    source_budget,
    weighted_budget,
)
from experiments.wind_bubble.run_four_bubbles import argument_parser, preflight
from experiments.wind_bubble.run_single_bubble import build_problem
from experiments.wind_bubble.source_activation import activation_plan


class SourceActivationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state, cls.base, cls.params, cls.registry, cls.helper = build_problem(
            argparse.Namespace(
                num_cells=32,
                num_snapshots=4,
                t_end=0.008,
                num_injection_cells=2,
                plasma_beta=None,
            )
        )
        cls.strengths = (1.5, 1.0, 0.75, 0.75)
        cls.budget = weighted_budget(source_budget(32), cls.strengths)

    def config(self, starts=()):
        return finalize_config(
            self.base._replace(
                wind_config=self.base.wind_config._replace(
                    source_positions=SOURCES,
                    source_strengths=self.strengths,
                    source_start_times=starts,
                )
            ),
            self.state.shape,
        )

    def test_preflight_records_active_durations_and_changed_total_budget(self):
        args = argument_parser().parse_args(
            [
                "--preflight-only",
                "--t-end",
                ".20",
                "--source-strengths",
                "1.5",
                "1",
                ".75",
                ".75",
                "--source-start-times",
                "0",
                ".02",
                ".04",
                ".06",
            ]
        )

        p = preflight(args)
        np.testing.assert_allclose(
            p["source_active_durations"], [0.2, 0.18, 0.16, 0.14]
        )
        np.testing.assert_allclose(
            p["prescribed_integrated_mechanical_energy"],
            np.asarray(p["weighted_budget"]["discrete_energy_rates"])
            * [0.2, 0.18, 0.16, 0.14],
        )
        self.assertLess(
            sum(p["prescribed_integrated_mechanical_energy"]),
            sum(p["weighted_budget"]["discrete_energy_rates"]) * 0.2,
        )

    def test_invalid_schedules_rejected(self):
        for starts in ([0, 0, 0], [0, 0, 0, -0.01], [0, 0, 0, np.nan], [0, 0, 0, 0.2]):
            with self.subTest(starts=starts), self.assertRaises(ValueError):
                activation_plan(starts, self.budget, 0.2, [0, 0.2])

        for starts in ([0] * 4, (0, 0), (0, 0, 0, -1), (0, 0, 0, np.inf)):
            with self.assertRaises(ValueError):
                self.config(starts)

        with self.assertRaisesRegex(ValueError, "adaptive"):
            finalize_config(
                self.config((0, 0.01, 0.02, 0.03))._replace(fixed_timestep=True),
                self.state.shape,
            )

    def test_timestep_lands_on_start_independently_of_analysis_schedule(self):
        starts = (0.0, 0.003, 0.005, 0.007)
        for time, expected in (
            (0.0, 0.003),
            (0.003, 0.002),
            (0.005, 0.002),
            (0.007, 0.01),
        ):
            actual = limit_wind_timestep(jnp.asarray(time), jnp.asarray(0.01), starts)
            self.assertAlmostEqual(float(actual), expected, places=8)
        self.assertEqual(limit_wind_timestep(0.0, 0.01, ()), 0.01)

    def test_no_early_injection_and_exact_per_source_rates(self):
        config = self.config((0.0, 0.002, 0.004, 0.006))
        dt = jnp.asarray(0.0001)
        centers = np.asarray(self.helper.geometric_centers)

        for time in (0.0, 0.002, 0.004, 0.006):
            after = np.asarray(
                _wind_injection(
                    self.state,
                    dt,
                    config,
                    self.params,
                    self.helper,
                    self.registry,
                    current_time=jnp.asarray(time),
                )
            )

            change = after - np.asarray(self.state)

            # Check the mass and energy rates separately for each source.
            for i, source in enumerate(SOURCES):
                mask = (
                    np.linalg.norm(centers - source, axis=-1)
                    <= 0.0625 - config.grid_spacing / 2
                )
                active = i * 0.002 <= time + 1e-12

                mass = (
                    change[self.registry.density_index][mask].sum()
                    * config.grid_spacing**3
                    / float(dt)
                )
                heat = (
                    change[self.registry.pressure_index][mask].sum()
                    * config.grid_spacing**3
                    / float(dt)
                    / (float(self.params.gamma) - 1)
                )

                if active:
                    np.testing.assert_allclose(
                        mass, self.budget["discrete_mass_rates"][i], rtol=4e-4
                    )
                    np.testing.assert_allclose(
                        heat, self.budget["discrete_energy_rates"][i], rtol=3e-5
                    )
                else:
                    np.testing.assert_array_equal(change[:, mask], 0)

        with self.assertRaisesRegex(ValueError, "beginning-of-step"):
            _wind_injection(
                self.state, dt, config, self.params, self.helper, self.registry
            )

    def test_explicit_zero_starts_preserve_original_injection_exactly(self):
        a = _wind_injection(
            self.state,
            jnp.asarray(0.001),
            self.config(),
            self.params,
            self.helper,
            self.registry,
        )

        b = _wind_injection(
            self.state,
            jnp.asarray(0.001),
            self.config((0.0,) * 4),
            self.params,
            self.helper,
            self.registry,
            current_time=jnp.asarray(0.0),
        )
        np.testing.assert_array_equal(a, b)

    def test_source_only_time_loop_integrates_active_duration_between_outputs(self):
        # Suppress hydro only in this accounting test: source masks and the real
        # adaptive loop remain active. Starts intentionally fall between outputs.
        config = self.config((0.001, 0.003, 0.005, 0.007))
        params = self.params._replace(
            t_end=0.008,
            dt_max=0.01,
            snapshot_timepoints=jnp.asarray([0.0, 0.002, 0.006, 0.008]),
        )
        config = config._replace(
            use_specific_snapshot_timepoints=True,
            print_elapsed_time=False,
            progress_bar=False,
        )

        module = importlib.import_module("astronomix.time_stepping.time_integration")

        def identity(state, *args):
            return state

        with patch.object(module, "_evolve_state_fv", identity):
            result = time_integration(self.state, config, params, self.registry)
            jax.block_until_ready(result)

        change = np.asarray(result.final_state) - np.asarray(self.state)
        centers = np.asarray(self.helper.geometric_centers)
        for i, source in enumerate(SOURCES):
            mask = (
                np.linalg.norm(centers - source, axis=-1)
                <= 0.0625 - config.grid_spacing / 2
            )
            mass = (
                change[self.registry.density_index][mask].sum() * config.grid_spacing**3
            )
            np.testing.assert_allclose(
                mass,
                self.budget["discrete_mass_rates"][i] * (0.008 - (0.001 + 0.002 * i)),
                rtol=5e-4,
            )

        # Output exactly at the first activation has no injection from that source
        # (the separate direct gate test covers the next step's activation).
        np.testing.assert_allclose(
            result.time_points, [0.0, 0.002, 0.006, 0.008], atol=1e-8
        )


if __name__ == "__main__":
    unittest.main()
