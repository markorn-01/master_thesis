"""Injection regression and source-aware collision-output checks."""

import argparse
import tempfile
import unittest
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from astronomix._modules._stellar_wind.stellar_wind import _wind_injection
from astronomix.option_classes.simulation_config import (
    finalize_config,
    FINITE_DIFFERENCE,
)
from experiments.wind_bubble.run_single_bubble import build_problem
from experiments.wind_bubble.run_two_bubbles import (
    SOURCES,
    INJECTION_RADIUS,
    make_catalog,
    CollisionWriter,
    compare_outputs,
)
from experiments.wind_bubble.two_bubble_source_budget import budget_plan


class TwoSourceInjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state, cls.config, cls.params, cls.registry, cls.helper = build_problem(
            argparse.Namespace(
                num_cells=32,
                num_snapshots=3,
                t_end=0.01,
                num_injection_cells=2,
                plasma_beta=None,
            )
        )

    def configuration(self, positions):
        c = self.config._replace(
            wind_config=self.config.wind_config._replace(source_positions=positions)
        )
        return finalize_config(c, self.state.shape)

    def inject(self, positions):
        return np.asarray(
            _wind_injection(
                self.state,
                jnp.asarray(0.001),
                self.configuration(positions),
                self.params,
                self.helper,
                self.registry,
            )
        )

    def test_explicit_center_preserves_original_source_exactly(self):
        np.testing.assert_array_equal(self.inject(()), self.inject(((0.5, 0.5, 0.5),)))

    def test_two_sources_equal_sum_of_disjoint_single_source_increments(self):
        a, b = [self.inject((source,)) for source in SOURCES]
        two, original = self.inject(SOURCES), np.asarray(self.state)

        np.testing.assert_allclose(
            two, original + (a - original) + (b - original), rtol=1e-6, atol=1e-8
        )
        np.testing.assert_allclose(two, two[:, ::-1, :, :], rtol=1e-6, atol=1e-8)

    def test_discrete_mass_and_energy_match_existing_ei_prescription(self):
        result, original = self.inject(SOURCES), np.asarray(self.state)
        dx = float(self.config.grid_spacing)
        centers = np.asarray(self.helper.geometric_centers)

        # Count the cells selected by the half-cell margin at each source.
        count = sum(
            int(
                (
                    np.linalg.norm(centers - s, axis=-1) <= INJECTION_RADIUS - dx / 2
                ).sum()
            )
            for s in np.asarray(SOURCES)
        )

        volume = 4 * np.pi * INJECTION_RADIUS**3 / 3
        mass = ((result - original)[self.registry.density_index]).sum() * dx**3
        energy = (
            ((result - original)[self.registry.pressure_index]).sum()
            * dx**3
            / (float(self.params.gamma) - 1)
        )

        self.assertGreater(count, 0)
        np.testing.assert_allclose(
            mass, 0.001 * 0.01 * count * dx**3 / volume, rtol=1e-4
        )
        np.testing.assert_allclose(
            energy, 0.001 * 0.5 * count * dx**3 / volume, rtol=1e-5
        )

    def test_rejects_overlapping_or_outside_sources(self):
        for positions in [
            ((0.5, 0.5, 0.5), (0.55, 0.5, 0.5)),
            ((0.02, 0.5, 0.5),),
            ((np.nan, 0.5, 0.5),),
        ]:
            with self.assertRaises(ValueError):
                self.configuration(positions)

    def test_rejects_unsupported_solver(self):
        c = self.configuration(SOURCES)._replace(solver_mode=FINITE_DIFFERENCE)
        with self.assertRaisesRegex(ValueError, "finite-volume EI"):
            finalize_config(c, self.state.shape)

    def test_budget_matched_parameters_drive_actual_ei_mass_and_energy(self):
        ref_plan = budget_plan(64)
        ref = dict(
            status="complete",
            source_positions=SOURCES,
            injection_radius=INJECTION_RADIUS,
            injection_prescription=(
                "existing EI analytic-volume normalization "
                "and radius-minus-half-cell mask"
            ),
            **{
                k: ref_plan[k]
                for k in [
                    "num_cells",
                    "injection_cell_counts",
                    "wind_terminal_velocity",
                    "wind_mass_loss_rate_per_source",
                    "discrete_mass_rates",
                    "discrete_energy_rates",
                ]
            },
        )

        # Match the coarse grid to the mass and energy rates on the 64³ grid.
        plan = budget_plan(32, ref)
        params = self.params._replace(
            wind_params=self.params.wind_params._replace(
                wind_mass_loss_rate=plan["wind_mass_loss_rate_per_source"]
            )
        )

        dt = 0.001
        result = np.asarray(
            _wind_injection(
                self.state,
                jnp.asarray(dt),
                self.configuration(SOURCES),
                params,
                self.helper,
                self.registry,
            )
        )

        # Integrate the increments over the grid and divide by the timestep.
        increment = result - np.asarray(self.state)
        dx = float(self.config.grid_spacing)
        mass = increment[self.registry.density_index].sum() * dx**3 / dt
        energy = (
            increment[self.registry.pressure_index].sum()
            * dx**3
            / (float(params.gamma) - 1)
            / dt
        )

        np.testing.assert_allclose(mass, sum(ref["discrete_mass_rates"]), rtol=1e-4)
        np.testing.assert_allclose(energy, sum(ref["discrete_energy_rates"]), rtol=1e-5)

    def test_prescribed_energy_rate_is_not_state_independent_net_deposition(self):
        before = self.state.at[self.registry.velocity_index.x].set(1.0)
        dt = 0.001
        config = self.configuration(SOURCES)
        after = _wind_injection(
            before, jnp.asarray(dt), config, self.params, self.helper, self.registry
        )

        def energy(state):
            a = np.asarray(state, dtype=float)
            speed2 = sum(
                a[k] ** 2
                for k in [
                    self.registry.velocity_index.x,
                    self.registry.velocity_index.y,
                    self.registry.velocity_index.z,
                ]
            )
            return (
                a[self.registry.pressure_index] / (float(self.params.gamma) - 1)
                + 0.5 * a[self.registry.density_index] * speed2
            )

        net = float(
            (energy(after) - energy(before)).sum()
            * float(config.grid_spacing) ** 3
            / dt
        )
        prescribed = sum(budget_plan(32)["discrete_energy_rates"])
        self.assertGreater(abs(net - prescribed), 1e-4)


class CollisionProductTests(unittest.TestCase):
    def fields(self):
        n = 32
        centers = np.stack(
            np.meshgrid(*([(np.arange(n) + 0.5) / n] * 3), indexing="ij"), axis=-1
        )
        shape = (n,) * 3

        # Place one detection inside each source and one between them.
        mask = np.zeros(shape, bool)
        mask[[11, 16, 20], 16, 16] = True
        normals = np.zeros((3,) + shape)
        normals[0] = 1

        fields = (
            mask,
            np.zeros(shape),
            normals,
            np.full(shape, 5.0),
            np.ones(shape),
            np.full(shape, 0.8),
            np.ones(shape),
            np.ones(shape, bool),
            np.full(shape, 4.0),
            np.full(shape, 4.0),
        )
        return fields, centers

    def test_excludes_both_sources_but_keeps_interaction_midplane(self):
        fields, centers = self.fields()
        catalog, total = make_catalog(0.1, fields, centers, 1 / 32)

        self.assertEqual(total, 3)
        self.assertEqual(len(catalog["positions"]), 1)
        self.assertTrue(catalog["upstream_inside_sources"][0, 1])
        self.assertTrue(catalog["downstream_inside_sources"][0, 0])
        self.assertNotIn("radii", catalog)
        self.assertNotIn("track_id", catalog)
        self.assertEqual(int(catalog["schema_version"]), 3)
        self.assertEqual(float(catalog["density_jump"][0]), 0.8)

    def test_source_exclusion_uses_refined_position_and_unknown_endpoints(self):
        fields, centers = self.fields()
        fields[1][11, 16, 16] = 3.0
        fields[-1][11, 16, 16] = np.nan
        catalog, _ = make_catalog(0.1, fields, centers, 1 / 32)

        self.assertEqual(len(catalog["positions"]), 2)
        self.assertFalse(catalog["sample_positions_valid"][0])
        self.assertFalse(catalog["upstream_inside_any_source"][0])

    def test_writer_histograms_and_equivalence_detect_altered_catalog(self):
        fields, centers = self.fields()
        with tempfile.TemporaryDirectory() as root:
            writers = [
                CollisionWriter(Path(root) / name, centers, 1 / 32)
                for name in ("online", "offline")
            ]
            try:
                for writer in writers:
                    writer.receive(0.1, *fields, np.ones((32, 32)), np.ones((32, 32)))

                self.assertTrue(compare_outputs(*writers)["passed"])
                self.assertEqual(writers[0].rows[0]["upstream_inside_any_source"], 1)
                with np.load(writers[0].directory / "histograms_0000.npz") as h:
                    self.assertEqual(h["mach_counts"].sum(), 1)
                    self.assertEqual(h["density_jump_counts"].sum(), 1)

                # Shift one saved position to check that the comparison catches it.
                p = writers[1].directory / "surfaces_0000.npz"
                with np.load(p) as a:
                    changed = {k: a[k] for k in a.files}
                changed["positions"][0, 0] += 0.01
                np.savez_compressed(p, **changed)
                with self.assertRaises(AssertionError):
                    compare_outputs(*writers)

                with self.assertRaises(ValueError):
                    writers[0].receive(
                        0.1, *fields, np.ones((32, 32)), np.ones((32, 32))
                    )
            finally:
                for writer in writers:
                    writer.close()


if __name__ == "__main__":
    unittest.main()
